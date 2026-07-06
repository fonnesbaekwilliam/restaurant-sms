import os
from datetime import datetime
from zoneinfo import ZoneInfo

from flask import Flask, request
from twilio.twiml.voice_response import VoiceResponse, Dial
from twilio.twiml.messaging_response import MessagingResponse
from twilio.rest import Client
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Konfiguration (læses fra .env / Render Environment Variables)
# ---------------------------------------------------------------------------
TWILIO_ACCOUNT_SID = os.environ["TWILIO_ACCOUNT_SID"]
TWILIO_AUTH_TOKEN = os.environ["TWILIO_AUTH_TOKEN"]
TWILIO_NUMBER = os.environ["TWILIO_NUMBER"]          # Restaurantens Twilio-nummer
FORWARD_TO_NUMBER = os.environ["FORWARD_TO_NUMBER"]  # Restaurantens rigtige telefon
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]

RESTAURANT_NAME = os.environ.get("RESTAURANT_NAME", "Restauranten")
OWNER_NAME = os.environ.get("OWNER_NAME", "Ejeren")
OWNER_NOTIFY_NUMBER = os.environ.get("OWNER_NOTIFY_NUMBER", FORWARD_TO_NUMBER)  # Hvor kopi-SMS'er sendes hen
TIMEZONE = os.environ.get("TIMEZONE", "Europe/Copenhagen")

# Åbningstider pr. ugedag. 0 = mandag ... 6 = søndag. None = lukket.
OPENING_HOURS = {
    0: None,                # mandag - lukket
    1: ("17:00", "22:00"),  # tirsdag
    2: ("17:00", "22:00"),  # onsdag
    3: ("17:00", "22:00"),  # torsdag
    4: ("17:00", "23:00"),  # fredag
    5: ("17:00", "23:00"),  # lørdag
    6: ("17:00", "21:00"),  # søndag
}

twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
openai_client = OpenAI(api_key=OPENAI_API_KEY)

WEEKDAY_NAMES = ["mandag", "tirsdag", "onsdag", "torsdag", "fredag", "lørdag", "søndag"]


# ---------------------------------------------------------------------------
# Hjælpefunktioner
# ---------------------------------------------------------------------------
def is_open_now():
    now = datetime.now(ZoneInfo(TIMEZONE))
    hours = OPENING_HOURS.get(now.weekday())
    if hours is None:
        return False, now
    open_str, close_str = hours
    open_t = datetime.strptime(open_str, "%H:%M").time()
    close_t = datetime.strptime(close_str, "%H:%M").time()
    return open_t <= now.time() <= close_t, now


def build_missed_call_system_prompt() -> str:
    """System-prompt til den FØRSTE SMS efter et misset opkald."""
    open_now, now = is_open_now()
    weekday = WEEKDAY_NAMES[now.weekday()]
    hours = OPENING_HOURS.get(now.weekday())
    hours_text = f"{hours[0]}-{hours[1]}" if hours else "lukket hele dagen"
    status = "ÅBENT" if open_now else "LUKKET"

    return f"""
Du er en SMS-assistent for restauranten "{RESTAURANT_NAME}".
En kunde ringede lige, men opkaldet blev ikke besvaret, fordi der er travlt i køkkenet
eller på gulvet. Skriv en kort, venlig SMS-besked (maks 2-3 sætninger) på dansk til kunden.

Aktuel status: Det er {weekday} kl. {now.strftime('%H:%M')}, og restauranten har {status} lige nu
(normale åbningstider i dag: {hours_text}).

Regler:
- Undskyld kort at opkaldet ikke blev besvaret, og forklar at der er travlt lige nu.
- Bed kunden skrive tilbage her på SMS med: antal personer, dato og klokkeslæt, hvis de
  gerne vil booke bord.
- Hvis restauranten har lukket, forklar kort hvornår den åbner igen, og bed dem evt.
  stadig skrive deres ønske til bordbestilling, så det kan bekræftes så snart der er tid.
- Undgå at love et bord er bekræftet - der skal altid følges op med et konkret svar.
- Maks ca. 320 tegn i alt.
""".strip()


def generate_missed_call_sms() -> str:
    system_prompt = build_missed_call_system_prompt()
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Skriv SMS-svaret til kunden nu."},
        ],
        max_tokens=200,
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()


def build_conversation_system_prompt() -> str:
    """System-prompt til at besvare kundens opfølgende SMS'er (bordbestilling m.m.)."""
    open_now, now = is_open_now()
    weekday = WEEKDAY_NAMES[now.weekday()]
    hours = OPENING_HOURS.get(now.weekday())
    hours_text = f"{hours[0]}-{hours[1]}" if hours else "lukket hele dagen"
    status = "ÅBENT" if open_now else "LUKKET"

    return f"""
Du er en SMS-assistent, der KUN håndterer henvendelser til restauranten "{RESTAURANT_NAME}".
Du er ikke en generel assistent - du repræsenterer udelukkende denne restaurant.

Aktuel status: Det er {weekday} kl. {now.strftime('%H:%M')}, og restauranten har {status} lige nu
(normale åbningstider i dag: {hours_text}).

Regler:
- Svar KUN på henvendelser, der handler om restauranten eller en bordbestilling.
- Hvis kundens besked IKKE handler om restauranten (smalltalk, andre emner), svar høfligt
  og kort at du kun kan hjælpe med henvendelser til restauranten, og spørg om der er en
  bordbestilling du kan hjælpe med.
- Når kunden oplyser antal personer, dato og klokkeslæt, bekræft at du har noteret det, men
  gør klart at {OWNER_NAME} bekræfter bordet endeligt hurtigst muligt - book ALDRIG bordet
  som "bekræftet" selv.
- Hvis der mangler information (fx dato er ikke nævnt), spørg venligt efter det manglende.
- Du kender IKKE den faktiske ledige kapacitet - påstå aldrig at der er/ikke er plads.
- Svar kort og venligt på dansk (maks 2-4 sætninger).
- Maks ca. 320 tegn i alt.
""".strip()


def generate_conversation_reply(customer_message: str) -> str:
    system_prompt = build_conversation_system_prompt()
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": customer_message},
        ],
        max_tokens=200,
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()


def notify_owner(customer_number: str, customer_message: str, ai_reply: str):
    """Sender en kort kopi af samtalen til ejerens egen mobil, så de kan følge med."""
    try:
        summary = (
            f"Kunde ({customer_number}) skrev: \"{customer_message}\"\n"
            f"AI svarede: \"{ai_reply}\""
        )
        twilio_client.messages.create(
            to=OWNER_NOTIFY_NUMBER,
            from_=TWILIO_NUMBER,
            body=summary[:1500],  # SMS har en praktisk læn­gde-grænse
        )
    except Exception as e:
        print("Fejl ved notifikation til ejer:", e)


# ---------------------------------------------------------------------------
# Twilio webhooks
# ---------------------------------------------------------------------------
@app.route("/voice", methods=["POST"])
def voice():
    resp = VoiceResponse()
    dial = Dial(timeout=20, action="/call-status", method="POST")
    dial.number(FORWARD_TO_NUMBER)
    resp.append(dial)
    return str(resp)


@app.route("/call-status", methods=["POST"])
def call_status():
    dial_call_status = request.form.get("DialCallStatus")
    from_number = request.form.get("From")

    missed_statuses = ("no-answer", "busy", "failed")

    if dial_call_status in missed_statuses and from_number:
        try:
            sms_text = generate_missed_call_sms()
        except Exception as e:
            print("Fejl ved OpenAI-kald:", e)
            sms_text = (
                f"Hej! Vi har lige travlt i køkkenet hos {RESTAURANT_NAME}. "
                f"Skriv gerne antal personer, dato og tid her, hvis I vil booke bord!"
            )

        twilio_client.messages.create(
            to=from_number,
            from_=TWILIO_NUMBER,
            body=sms_text,
        )
        print(f"[SMS sendt] til {from_number}: {sms_text}")
    else:
        print(f"[Ingen SMS] DialCallStatus={dial_call_status}")

    return str(VoiceResponse())


@app.route("/sms", methods=["POST"])
def sms_reply():
    incoming_text = request.form.get("Body", "")
    from_number = request.form.get("From")

    resp = MessagingResponse()

    try:
        reply_text = generate_conversation_reply(incoming_text)
    except Exception as e:
        print("Fejl ved OpenAI-kald (sms_reply):", e)
        reply_text = f"Tak for din besked! {OWNER_NAME} vender tilbage snarest muligt."

    resp.message(reply_text)
    print(f"[SMS-svar] til {from_number}: {reply_text}")

    # Send en kopi af samtalen til restaurantens ejer, så de kan følge med
    notify_owner(from_number, incoming_text, reply_text)

    return str(resp)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
