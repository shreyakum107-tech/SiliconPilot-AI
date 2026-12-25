"""Decide which chat messages are only small talk. Everything else goes to the selected AI provider."""
from __future__ import annotations

import re

# A message is small talk only when it consists entirely of these phrases, so
# "Hi, how do I size the tail device?" is a question and "Hi, thanks!" is not.
_PHRASES = (
    "hi", "hello", "hey", "hiya", "howdy", "heya", "yo",
    "good morning", "good afternoon", "good evening", "good day", "morning", "afternoon", "evening",
    "how are you", "how are you doing", "how are you doing today",
    "how's it going", "hows it going", "how are things", "how do you do",
    "thanks", "thank you", "thx", "many thanks", "thank you very much", "thanks a lot", "appreciate it",
    "ok", "okay", "got it", "understood", "all right", "alright",
    "sure", "sounds good", "great", "cool", "nice", "fine", "perfect", "noted", "roger", "clear",
    "bye", "goodbye", "see you", "see you later", "take care", "have a good day", "have a nice day", "talk to you later",
    "help", "commands", "menu", "what can you do", "what do you do", "your capabilities",
    "help me get started", "who are you", "what is siliconpilot", "what is siliconpilot ai",
)
# Words that may accompany a phrase but mean nothing on their own.
_FILLERS = ("there", "siliconpilot", "siliconpilot ai", "again", "everyone", "so much", "for your help", "for the help", "for that", "for the explanation", "please", "and")


def _alternatives(phrases: tuple[str, ...]) -> str:
    return "|".join(re.escape(item) for item in sorted(phrases, key=len, reverse=True))


# The atomic group (?>...) keeps matching time proportional to the message length.
_SMALL_TALK = re.compile(rf"(?:(?>{_alternatives(_PHRASES + _FILLERS)})(?: |$))+")


def normalize(text: str) -> str:
    """Lower-case words separated by single spaces, keeping letters of every language."""
    return re.sub(r"[^\w']+", " ", (text or "").lower().replace("\u2019", "'")).strip()


def is_small_talk(text: str) -> bool:
    """True when the whole message is greetings, thanks, acknowledgements, farewells or a help command."""
    clean = normalize(text)
    return bool(clean) and clean not in _FILLERS and bool(_SMALL_TALK.fullmatch(clean))
