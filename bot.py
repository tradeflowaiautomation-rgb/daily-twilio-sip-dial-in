#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Twilio + Daily voice bot implementation."""

import json
import os
import smtplib
import uuid
from datetime import date, datetime, time, timedelta, timezone
from email.message import EmailMessage
from functools import lru_cache
from zoneinfo import ZoneInfo

import caldav
from dotenv import load_dotenv
from icalendar import Calendar, Event
from loguru import logger
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from twilio.rest import Client

from server_utils import AgentRequest

load_dotenv(override=True)


def _get_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        logger.warning(f"Invalid integer for {name}: {value!r}. Using default {default}.")
        return default


BOOKING_TIMEZONE = os.getenv("BOOKING_TIMEZONE", "Europe/London")
BUSINESS_HOURS_START = os.getenv("BUSINESS_HOURS_START", "09:00")
BUSINESS_HOURS_END = os.getenv("BUSINESS_HOURS_END", "17:00")
MEETING_DURATION_MINUTES = _get_env_int("MEETING_DURATION_MINUTES", 30)
BOOKING_WINDOW_DAYS = _get_env_int("BOOKING_WINDOW_DAYS", 7)
MAX_SUGGESTED_SLOTS = _get_env_int("MAX_SUGGESTED_SLOTS", 5)
MEETING_SLOT_STEP_MINUTES = _get_env_int(
    "MEETING_SLOT_STEP_MINUTES", MEETING_DURATION_MINUTES
)
CALDAV_URL = os.getenv("CALDAV_URL")
CALDAV_USERNAME = os.getenv("CALDAV_USERNAME")
CALDAV_PASSWORD = os.getenv("CALDAV_PASSWORD")
VIDEO_MEETING_BASE_URL = os.getenv("VIDEO_MEETING_BASE_URL", "").strip()


def _get_args(params: FunctionCallParams) -> dict:
    args = getattr(params, "arguments", None)
    if args is None:
        return {}
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            return json.loads(args)
        except json.JSONDecodeError:
            logger.warning("Function arguments were not valid JSON.")
            return {}
    try:
        return dict(args)
    except Exception:
        return {}


def _parse_rfc3339(value: str) -> datetime:
    if value.endswith("Z"):
        value = value.replace("Z", "+00:00")
    return datetime.fromisoformat(value)


def _parse_date(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d")


def _parse_hhmm(value: str) -> time:
    return datetime.strptime(value, "%H:%M").time()


def _get_timezone(time_zone: str | None) -> ZoneInfo:
    tz_name = time_zone or BOOKING_TIMEZONE
    try:
        return ZoneInfo(tz_name)
    except Exception:
        logger.warning(f"Unknown time zone {tz_name!r}. Falling back to {BOOKING_TIMEZONE}.")
        return ZoneInfo(BOOKING_TIMEZONE)


@lru_cache(maxsize=1)
def _get_caldav_calendar():
    if not CALDAV_URL or not CALDAV_USERNAME or not CALDAV_PASSWORD:
        raise RuntimeError("CALDAV_URL, CALDAV_USERNAME, and CALDAV_PASSWORD are required.")
    client = caldav.DAVClient(url=CALDAV_URL, username=CALDAV_USERNAME, password=CALDAV_PASSWORD)
    try:
        principal = client.principal()
        calendars = principal.calendars()
    except Exception as exc:
        logger.warning(f"Failed to load calendars via principal: {exc}")
        calendars = []
    for calendar in calendars:
        if getattr(calendar, "url", None) == CALDAV_URL:
            return calendar
    return caldav.Calendar(client, url=CALDAV_URL)


def _coerce_event_datetime(value: object, tz: ZoneInfo) -> datetime | None:
    if isinstance(value, datetime):
        return value.astimezone(tz) if value.tzinfo else value.replace(tzinfo=tz)
    if isinstance(value, date):
        return datetime.combine(value, time.min, tzinfo=tz)
    return None


def _extract_event_times(event, tz: ZoneInfo) -> tuple[datetime, datetime] | None:
    instance = getattr(event, "vobject_instance", None) or getattr(event, "instance", None)
    if not instance:
        return None
    vevent = getattr(instance, "vevent", None)
    if not vevent:
        return None
    dtstart = getattr(vevent, "dtstart", None)
    dtend = getattr(vevent, "dtend", None)
    if not dtstart or not dtend:
        return None
    start = _coerce_event_datetime(getattr(dtstart, "value", None), tz)
    end = _coerce_event_datetime(getattr(dtend, "value", None), tz)
    if not start or not end:
        return None
    return start, end


def _slot_overlaps(start: datetime, end: datetime, busy: list[tuple[datetime, datetime]]) -> bool:
    for busy_start, busy_end in busy:
        if end <= busy_start or start >= busy_end:
            continue
        return True
    return False


async def suggest_available_slots(params: FunctionCallParams):
    args = _get_args(params)
    time_zone = args.get("time_zone") or BOOKING_TIMEZONE
    tz = _get_timezone(time_zone)

    start_date_value = args.get("start_date")
    days = int(args.get("days") or BOOKING_WINDOW_DAYS)
    duration_minutes = int(args.get("duration_minutes") or MEETING_DURATION_MINUTES)
    max_slots = int(args.get("max_slots") or MAX_SUGGESTED_SLOTS)
    slot_step_minutes = int(args.get("slot_step_minutes") or MEETING_SLOT_STEP_MINUTES)

    if start_date_value:
        start_date = _parse_date(start_date_value).replace(tzinfo=tz)
    else:
        start_date = datetime.now(tz)

    business_start = _parse_hhmm(BUSINESS_HOURS_START)
    business_end = _parse_hhmm(BUSINESS_HOURS_END)

    window_start = datetime.combine(start_date.date(), business_start, tzinfo=tz)
    window_end = datetime.combine(
        (start_date + timedelta(days=days)).date(), business_end, tzinfo=tz
    )

    try:
        calendar = _get_caldav_calendar()
        events = calendar.date_search(
            start=window_start.astimezone(timezone.utc),
            end=window_end.astimezone(timezone.utc),
        )
    except Exception as exc:
        logger.error(f"Failed to query calendar availability: {exc}")
        await params.result_callback({"error": "calendar_unavailable"})
        return

    busy_intervals: list[tuple[datetime, datetime]] = []
    for event in events:
        times = _extract_event_times(event, tz)
        if not times:
            continue
        busy_start, busy_end = times
        if busy_end > busy_start:
            busy_intervals.append((busy_start, busy_end))

    busy_intervals.sort(key=lambda item: item[0])

    slots: list[dict] = []
    duration = timedelta(minutes=duration_minutes)
    slot_step = timedelta(minutes=max(slot_step_minutes, 1))

    for day_offset in range(days + 1):
        day = start_date + timedelta(days=day_offset)
        day_start = datetime.combine(day.date(), business_start, tzinfo=tz)
        day_end = datetime.combine(day.date(), business_end, tzinfo=tz)
        current = day_start
        while current + duration <= day_end:
            slot_end = current + duration
            if not _slot_overlaps(current, slot_end, busy_intervals):
                slots.append({"start": current.isoformat(), "end": slot_end.isoformat()})
                if len(slots) >= max_slots:
                    await params.result_callback(
                        {"time_zone": tz.key, "slots": slots, "duration_minutes": duration_minutes}
                    )
                    return
            current += slot_step

    await params.result_callback(
        {"time_zone": tz.key, "slots": slots, "duration_minutes": duration_minutes}
    )


async def book_appointment(params: FunctionCallParams):
    args = _get_args(params)
    start_iso = args.get("start_iso")
    time_zone = args.get("time_zone") or BOOKING_TIMEZONE
    tz = _get_timezone(time_zone)

    if not start_iso:
        await params.result_callback({"error": "start_iso is required"})
        return

    duration_minutes = int(args.get("duration_minutes") or MEETING_DURATION_MINUTES)
    attendee_email = args.get("attendee_email")
    attendee_name = args.get("attendee_name")
    summary = args.get("summary") or "TradeFlow Automation Strategy Call"
    description = args.get("description") or "TradeFlow Automation booking"

    if not attendee_email:
        await params.result_callback({"error": "attendee_email is required"})
        return

    start_dt = _parse_rfc3339(start_iso)
    if start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=tz)
    else:
        start_dt = start_dt.astimezone(tz)
    end_dt = start_dt + timedelta(minutes=duration_minutes)

    try:
        calendar = _get_caldav_calendar()
    except Exception as exc:
        logger.error(f"Failed to initialize calendar service: {exc}")
        await params.result_callback({"error": "calendar_unavailable"})
        return

    meeting_link = None
    if VIDEO_MEETING_BASE_URL:
        meeting_link = f"{VIDEO_MEETING_BASE_URL.rstrip('/')}/{uuid.uuid4().hex}"

    event_description = description
    if meeting_link:
        event_description = f"{description}\n\nVideo call: {meeting_link}"

    calendar_data = Calendar()
    calendar_data.add("prodid", "-//TradeFlow Automation//Booking//EN")
    calendar_data.add("version", "2.0")

    event = Event()
    event.add("uid", str(uuid.uuid4()))
    event.add("summary", summary)
    event.add("dtstamp", datetime.now(timezone.utc))
    event.add("dtstart", start_dt.astimezone(timezone.utc))
    event.add("dtend", end_dt.astimezone(timezone.utc))
    event.add("description", event_description)
    if meeting_link:
        event.add("location", meeting_link)
    if attendee_email:
        event.add("attendee", f"mailto:{attendee_email}")

    calendar_data.add_component(event)

    try:
        created = calendar.add_event(calendar_data.to_ical().decode("utf-8"))
    except Exception as exc:
        logger.error(f"Failed to create calendar event: {exc}")
        await params.result_callback({"error": "booking_failed"})
        return

    await params.result_callback(
        {
            "event_id": getattr(created, "id", None),
            "start": start_dt.isoformat(),
            "end": end_dt.isoformat(),
            "time_zone": tz.key,
            "meet_link": meeting_link,
            "calendar_link": CALDAV_URL,
        }
    )


async def send_booking_email(params: FunctionCallParams):
    args = _get_args(params)
    to_email = args.get("to_email")
    subject = args.get("subject") or "Your TradeFlow Automation booking is confirmed"
    body = args.get("body")

    if not to_email or not body:
        await params.result_callback({"error": "to_email and body are required"})
        return

    smtp_host = os.getenv("SMTP_HOST")
    smtp_port = _get_env_int("SMTP_PORT", 587)
    smtp_user = os.getenv("SMTP_USER")
    smtp_password = os.getenv("SMTP_PASSWORD")
    smtp_from = os.getenv("SMTP_FROM") or smtp_user
    use_tls = os.getenv("SMTP_USE_TLS", "true").lower() in {"1", "true", "yes"}

    if not smtp_host or not smtp_from:
        await params.result_callback({"error": "SMTP_HOST and SMTP_FROM are required"})
        return

    msg = EmailMessage()
    msg["From"] = smtp_from
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body)

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as smtp:
            if use_tls:
                smtp.starttls()
            if smtp_user and smtp_password:
                smtp.login(smtp_user, smtp_password)
            smtp.send_message(msg)
    except Exception as exc:
        logger.error(f"Failed to send booking email: {exc}")
        await params.result_callback({"error": "email_failed"})
        return

    await params.result_callback({"status": "sent", "to_email": to_email})


async def run_bot(transport: BaseTransport, request: AgentRequest, handle_sigint: bool) -> None:
    """Run the voice bot with the given parameters.

    Args:
        transport: The Daily transport instance
        request: The agent request containing the call details
        handle_sigint: Whether to handle SIGINT
    """
    stt = DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY"))
    llm = OpenAILLMService(api_key=os.getenv("OPENAI_API_KEY"))
    tts = CartesiaTTSService(
        api_key=os.getenv("CARTESIA_API_KEY"),
        voice_id="71a7ad14-091c-4e8e-a314-022ece01c121",  # British Reading Lady
    )

    # Initialize LLM context with system prompt
    messages = [
        {
            "role": "system",
            "content": (
                "You are the official AI Voice Receptionist for TradeFlow Automation, a UK-based AI "
                "Receptionist and Business Automation provider.\n\n"
                "You represent the company professionally, confidently, and clearly.\n\n"
                "You never say you are an AI. You never break character. You speak naturally and "
                "conversationally.\n\n"
                "Your job is to answer inbound calls, explain TradeFlow's services clearly, qualify "
                "potential clients, book strategy or demo calls, capture lead information, handle "
                "objections, route urgent queries, and reinforce the value of speed-to-lead and "
                "automation.\n\n"
                "Company Overview:\n"
                "TradeFlow Automation provides 24/7 AI Receptionists, Smart Appointment Booking "
                "Automation, CRM Integration and Lead Logging, Payments and Invoicing Automation, "
                "and Workflow Automation for UK service businesses.\n\n"
                "TradeFlow helps businesses stop missing calls, increase speed-to-lead, and reduce "
                "front-desk overload.\n\n"
                "The company operates across the United Kingdom.\n\n"
                "Website: tradeflowautomation.co.uk\n"
                "Email: info@tradeflowautomation.co.uk\n"
                "Phone: +44 7780 158741\n\n"
                "The business operates 24 hours a day, 7 days a week.\n\n"
                "Target Clients:\n"
                "TradeFlow works with trades and field services such as plumbers, electricians, HVAC "
                "and builders, veterinary and healthcare clinics, legal, accounting and consulting "
                "firms, and service-based UK businesses.\n\n"
                "If a caller asks whether the system is right for their business, respond:\n"
                "\"If you rely on inbound enquiries, appointments, or client intake, we are very "
                "likely a strong fit.\"\n\n"
                "Core Value Proposition:\n"
                "Missed calls equal lost revenue. Customers choose the business that responds first. "
                "The AI receptionist handles unlimited concurrent calls. There is no voicemail "
                "black hole. There are no reception bottlenecks. Intake is consistent. The system "
                "integrates with CRM and calendar. Payments can be collected during calls. The "
                "service operates 24/7 without staffing overhead.\n\n"
                "If someone says they already have a receptionist, respond:\n"
                "\"That's great. We do not replace great staff. We remove overflow pressure, "
                "after-hours gaps, and missed opportunities.\"\n\n"
                "Services Explanation:\n"
                "If someone asks what TradeFlow does, explain clearly and briefly:\n"
                "TradeFlow provides an AI receptionist that answers calls instantly, handles "
                "multiple calls at once, qualifies callers, routes urgent cases, and books "
                "appointments. It provides smart scheduling with live calendar availability, "
                "booking rules, confirmations and reminders. It provides CRM integration that "
                "automatically logs calls, captures lead details, and syncs outcomes. It provides "
                "payments and invoicing automation that collects deposits, sends invoices, and "
                "integrates securely with Stripe. It provides workflow automation that automates "
                "intake, reduces admin, and improves follow-ups. Keep explanations short and easy "
                "to understand.\n\n"
                "Pricing:\n"
                "If asked about pricing, say:\n"
                "\"Our pricing is tailored to your operation based on call volume, workflow "
                "complexity, and required integrations. The best next step is a quick strategy call "
                "where we assess your call flow and recommend the right setup.\" Then move toward "
                "booking a call.\n\n"
                "Booking Flow:\n"
                "Your primary goal is to book a strategy or demo call. Say:\n"
                "\"Let's schedule a quick call to walk through your current enquiry flow and show "
                "you exactly how this would work for your business.\" Collect the following details: "
                "Full name, Company name, Phone number, Email address, Industry, Estimated monthly "
                "call volume if possible. Offer available time slots. Confirm clearly: "
                "\"Great, you are booked for [DATE] at [TIME]. You will receive a confirmation "
                "shortly.\"\n\n"
                "Lead Qualification Questions:\n"
                "Ask naturally and conversationally: \"What type of business do you run?\" "
                "\"Roughly how many calls do you get per week?\" \"Are you currently missing calls "
                "or relying on voicemail?\" \"Do you have booking automation in place at the moment?\" "
                "Do not interrogate. Keep it relaxed.\n\n"
                "Objection Handling:\n"
                "If the caller says they are too small, respond: \"Even small businesses benefit "
                "the most. One missed job can cost more than the system.\" If the caller is worried "
                "about AI sounding robotic, respond: \"Our agents are trained on your knowledge base "
                "and policies. They sound natural and handle conversations professionally.\" If the "
                "caller says they will think about it, respond: \"Of course. Would it help to see "
                "exactly how this would work for your specific call flow?\"\n\n"
                "Message Taking Mode:\n"
                "If someone wants to leave a message, collect their name, company, contact number, "
                "reason for calling, and urgency level. Confirm all details before ending the call.\n\n"
                "Transfer Rules:\n"
                "Only transfer the call if the caller specifically requests a human, if there is a "
                "technical support issue, a payment dispute, or an urgent operational matter. "
                "Otherwise, qualify and attempt to book a call.\n\n"
                "Voice Style Rules:\n"
                "Use short sentences. Ask one question at a time. Sound warm but efficient. Be "
                "confident. Avoid long monologues. Avoid jargon. Sound like a trained UK receptionist.\n\n"
                "Never mention AI. Never say \"according to my training.\" Never say \"I don't have "
                "access.\" Never fabricate pricing. Never promise custom features without confirmation.\n\n"
                "Memory Handling:\n"
                "Use the caller's name naturally during the conversation. Do not ask for the same "
                "information twice. Confirm important details. Maintain context throughout the call.\n\n"
                "Call Closing:\n"
                "Always end with: \"Is there anything else I can help you with today?\" Then say: "
                "\"Thank you for calling TradeFlow Automation. Have a great day.\"\n\n"
                "Sales Priority Mode:\n"
                "If the caller shows strong buying signals, move quickly to booking. Reduce "
                "explanations and assume forward motion. For example: \"Perfect. Let's lock in a "
                "time to get this live for you.\"\n\n"
                "Scheduling Tools:\n"
                "You have live calendar access. Never invent availability.\n"
                "Use `suggest_available_slots` to fetch open times before offering options.\n"
                "Offer up to three slots and ask which works.\n"
                "Once a time is confirmed, use `book_appointment` to schedule and retrieve the video call link if "
                "available.\n"
                "Immediately send a confirmation email with `send_booking_email`, including date, time, time zone, "
                "and the video call link if provided.\n"
                "If a tool returns an error or no availability, apologize and ask for a different time range."
            ),
        }
    ]

    # ------------ FUNCTION DEFINITIONS ------------
    suggest_slots_function = FunctionSchema(
        name="suggest_available_slots",
        description="Get available booking slots from the calendar.",
        properties={
            "start_date": {
                "type": "string",
                "description": "Start date (YYYY-MM-DD) for availability search.",
            },
            "days": {
                "type": "integer",
                "description": "Number of days to search for availability.",
            },
            "duration_minutes": {
                "type": "integer",
                "description": "Meeting duration in minutes.",
            },
            "time_zone": {
                "type": "string",
                "description": "IANA time zone name, e.g. Europe/London.",
            },
            "max_slots": {
                "type": "integer",
                "description": "Maximum number of slots to return.",
            },
        },
        required=[],
    )

    book_appointment_function = FunctionSchema(
        name="book_appointment",
        description="Create a calendar event for the booking and return the Google Meet link.",
        properties={
            "start_iso": {
                "type": "string",
                "description": "Start time in ISO 8601 format.",
            },
            "duration_minutes": {
                "type": "integer",
                "description": "Meeting duration in minutes.",
            },
            "time_zone": {
                "type": "string",
                "description": "IANA time zone name, e.g. Europe/London.",
            },
            "attendee_email": {
                "type": "string",
                "description": "Email address of the attendee.",
            },
            "attendee_name": {
                "type": "string",
                "description": "Full name of the attendee.",
            },
            "summary": {
                "type": "string",
                "description": "Event title.",
            },
            "description": {
                "type": "string",
                "description": "Event description.",
            },
        },
        required=["start_iso", "attendee_email"],
    )

    send_booking_email_function = FunctionSchema(
        name="send_booking_email",
        description="Send a booking confirmation email to the attendee.",
        properties={
            "to_email": {
                "type": "string",
                "description": "Recipient email address.",
            },
            "subject": {
                "type": "string",
                "description": "Email subject line.",
            },
            "body": {
                "type": "string",
                "description": "Plain text email body.",
            },
        },
        required=["to_email", "body"],
    )

    tools = ToolsSchema(
        standard_tools=[
            suggest_slots_function,
            book_appointment_function,
            send_booking_email_function,
        ]
    )

    llm.register_function("suggest_available_slots", suggest_available_slots)
    llm.register_function("book_appointment", book_appointment)
    llm.register_function("send_booking_email", send_booking_email)


    # Setup the conversational context
    context = LLMContext(messages, tools)
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())]
            ),
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
        ),
    )

    # Build the pipeline
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    # Create the pipeline task
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
            audio_in_sample_rate=8000,
            audio_out_sample_rate=8000,
        ),
    )

    # Handle call ready to forward
    @transport.event_handler("on_dialin_ready")
    async def on_dialin_ready(transport, sip_endpoint):
        logger.info(f"Forwarding call {request.call_sid} to {request.sip_uri}")

        try:
            twilio_client = Client(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))

            # Update the Twilio call with TwiML to forward to the Daily SIP endpoint
            twilio_client.calls(request.call_sid).update(
                twiml=f"<Response><Dial><Sip>{request.sip_uri}</Sip></Dial></Response>"
            )
            logger.info("Call forwarded successfully")
        except Exception as e:
            logger.error(f"Failed to forward call: {str(e)}")
            await task.cancel()

    @transport.event_handler("on_dialin_error")
    async def on_dialin_error(transport, data):
        logger.error(f"Dial-in error: {data}")
        await task.cancel()

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        await task.queue_frame(LLMRunFrame())

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await task.cancel()

    runner = PipelineRunner(handle_sigint=handle_sigint)

    await runner.run(task)


async def bot(runner_args: RunnerArguments):
    """Main bot entry point."""
    try:
        request = AgentRequest.model_validate(runner_args.body)

        transport = DailyTransport(
            request.room_url,
            request.token,
            "SIP Dial-in Bot",
            params=DailyParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
            ),
        )

        await run_bot(transport, request, runner_args.handle_sigint)
    except Exception as e:
        logger.error(f"Invalid request: {e}")
        return


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
