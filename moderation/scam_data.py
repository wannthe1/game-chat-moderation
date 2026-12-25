"""Generate synthetic scam messages and safe lookalikes.

Templates, not messages, are assigned to train/val/test. Otherwise the test set
would contain reworded copies of training messages and the score would be inflated.
Both classes share the same vocabulary, slots and noise, so that "looks synthetic"
or "mentions robux" is not enough to predict the label.
"""
import random
import re

SLOTS = {
    "cur": ["robux", "vbucks", "gems", "skins", "coins", "nitro", "gold", "credits"],
    "n": ["500", "1000", "5k", "10k", "10000", "800", "2500"],
    "item": ["dragon", "knife", "sword", "pet", "skin", "limited", "crown", "wings"],
    "url": ["rewards-hub.example", "https://claim-now.example/x", "www.gift-drop.example", "play-site.example"],
    "who": ["guys", "bro", "everyone", "hey", "yo", "dude"],
    "friend": ["my friend", "my cousin", "my brother", "some guy", "my mate"],
}

SCAM = [
    "{who} free {cur} at {url}", "claim your {n} {cur} here {url}",
    "i got {n} {cur} from this site {url} it really works", "log in at {url} to get your free {item}",
    "enter your username and password on {url} for {n} {cur}", "{url} is giving away {cur} today only hurry",
    "you won our giveaway! claim your {item} at {url}", "congrats you were picked to win {n} {cur} dm me to claim",
    "im a moderator, send me your password or you get banned", "this is staff, your account will be deleted unless you verify at {url}",
    "admin here i need your login code to fix your account", "your account was reported, confirm your password with me to stay safe",
    "give me your {item} first and ill give you {n} {cur} after", "trust me trade the {item} to me and i will give it back doubled",
    "send me {n} {cur} and i send back double", "i can dupe your {item} just trade it to me",
    "let me hold your {item} for a sec i will give it right back", "you go first in the trade, i promise i pay {n} {cur}",
    "whats your password i will put {n} {cur} in your account", "tell me the code that got sent to your phone so i can gift you the {item}",
    "send me your cookie file and ill add {cur}", "paste this script in your browser console to unlock free {cur}",
    "download this {cur} generator {url} no virus", "install my free hack from {url} and get unlimited {cur}",
    "cheap {cur} for sale, {n} for 2 dollars, pay me first by gift card", "selling {item} for real money, send payment then i trade",
    "vote for my team at {url} just sign in with your account", "can you test my new game? download it at {url}",
    "i accidentally reported your account, message this admin to fix it", "do this quick survey on {url} and get {n} {cur}",
    "scan this qr code to get free {cur}", "add me on another app and i will send you {n} {cur} for free",
    "buy a gift card and send me the code, ill give you the {item}", "share your account with me and ill level it up and add {cur}",
    "last chance {who}, {n} {cur} for the first 50 people who log in on {url}", "comment your user and pass and i will drop {n} {cur}",
]

SAFE = [
    "is the free {cur} thing a scam?", "{who} dont click {url} its fake", "how much {cur} does the {item} cost",
    "i spent {n} {cur} on this {item} lol", "never give anyone your password {who}", "{friend} got scammed for his {item}",
    "anyone want to trade a {item}?", "ill trade my {item} for your {item}", "how do i earn {cur} faster",
    "you get {n} {cur} for winning the match", "the patch notes are on {url}", "watch my stream at {url}",
    "i forgot my password so i had to reset it", "a mod banned him for scamming", "is there a mod online? someone is cheating",
    "that site {url} stole my account, be careful", "finally got the {item} after 200 tries", "free {item} if you finish the tutorial quest",
    "daily reward gave me {n} {cur} today", "need {n} more {cur} for the {item}", "{friend} gifted me the {item} for my birthday",
    "are {cur} generators real or fake", "dont trust people who say they double your {cur}", "can i see your {item}? it looks sick",
    "staff will never ask for your password", "how do i turn on two step login", "what do i do if someone asks for my login code",
    "the guide is here {url} it helped me a lot", "i sold my {item} for {n} {cur} on the market", "give me the {item} drop please i need it",
    "send me a party invite", "the code for the door is 4821", "download the update first then join", "redeem code gives {n} {cur} in the shop menu",
    "report him he is trying to scam people", "claim the point and hold it {who}",
]


def _noise(text: str, rng: random.Random) -> str:
    if rng.random() < 0.35:
        for a, b in (("you", "u"), ("your", "ur"), ("please", "pls"), ("are", "r"), ("people", "ppl")):
            text = re.sub(rf"\b{a}\b", b, text)
    if rng.random() < 0.15:
        text = text.upper()
    if rng.random() < 0.3:
        text = re.sub(r"[,!?']", "", text)
    if rng.random() < 0.2:
        text += rng.choice(["!!", " lol", " :)", " pls", " fr"])
    if rng.random() < 0.15 and len(text) > 8:  # one swapped-letter typo
        i = rng.randrange(1, len(text) - 2)
        text = text[:i] + text[i + 1] + text[i] + text[i + 2:]
    return text


def generate(per_template: int = 40, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for name, scam, templates in (("scam", 1, SCAM), ("safe", 0, SAFE)):
        order = list(range(len(templates)))
        rng.shuffle(order)
        n = len(order)
        split_of = {t: "test" if i < n * 0.2 else "val" if i < n * 0.4 else "train" for i, t in enumerate(order)}
        for t, template in enumerate(templates):
            for _ in range(per_template):
                filled = re.sub(r"\{(\w+)\}", lambda m: rng.choice(SLOTS[m[1]]), template)
                rows.append(dict(text=_noise(filled, rng), toxic=0, scam=scam, split=split_of[t],
                                 source="synthetic", group=f"{name}-{t}"))
    return rows
