"""Training data for the public browser demo: nothing here comes from CONDA, which has no stated license.

Civil Comments (CC0) teaches what toxic writing looks like. Written templates add short game chat,
which news comments lack. Whole templates are held out for validation, as in scam_data.py.
"""
import random
import re

import pandas as pd

from .robust_data import _bucket, handwritten_tests, identity_templates
from .build_data import ROOT
from .scam_data import _noise, generate
from .text import clean

SLOTS = {
    "bad": ["trash", "garbage", "useless", "terrible", "pathetic", "a joke", "awful", "braindead", "so bad", "worthless", "disgusting"],
    "name": ["noob", "idiot", "loser", "clown", "moron", "bot", "dog", "dumbass", "scrub", "bitch", "asshole", "trash can", "kid"],
    "role": ["mid", "support", "healer", "tank", "carry", "jungler", "sniper", "team", "goalie", "driver", "builder", "leader"],
    "thing": ["boss", "dragon", "tower", "base", "flag", "bomb", "door", "castle", "car", "chest", "egg", "gate"],
    "place": ["left", "right", "mid", "top", "bottom", "spawn", "the bridge", "the roof", "the shop", "the cave", "a site"],
    "gear": ["sword", "shield", "bow", "helmet", "potion", "gun", "pet", "axe", "map", "key", "trap"],
    "hi": ["guys", "team", "bro", "everyone", "man", "dude"],
    "t": ["5", "10", "20", "30", "2", "15"],
}

TOXIC = [
    "you are {bad}", "{role} is {bad}", "our {role} is {bad}", "uninstall {name}", "delete the game {name}", "{bad} team", "{bad} {role}",
    "{bad} player", "shut up {name}", "stfu {name}", "fuck you {name}", "fuck off", "you {name}", "what a {name}", "{name} {role}",
    "kill yourself {name}", "kys", "go die {name}", "i hope you die", "you suck {name}", "you suck at this game", "you play like a {name}",
    "report this {name} {role}", "reported for being {bad}", "ez game {name}", "so easy lol {bad} players", "ez noobs", "cry more {name}",
    "stop feeding {name}", "nice feed {name}", "how are you this bad", "worst {role} i have ever seen", "never play {role} again {name}",
    "you are the reason we lose", "are you blind {name}", "are you stupid", "do you have a brain {name}", "use your brain {name}",
    "nobody likes you {name}", "everyone hates you", "go play with dolls {name}", "learn to play {name}", "l2p {name}", "gtfo {name}",
    "piece of shit {role}", "you piece of shit", "bunch of {name}s", "this team is full of {name}s", "your whole family is {bad}",
    "get cancer {name}", "stupid {role}", "dumb {role}", "fucking {name}", "fucking {bad} {role}", "lick my balls {name}", "suck my dick",
    "get good {name}", "you got owned {name}", "sit down {name}", "trash talk all day but still {bad}", "even a bot plays better than you",
    "my grandma plays better than you {name}", "quit the game you are {bad}", "pls quit {name}", "ill find you and beat you up {name}",
    "no wonder you have no friends", "you are an embarrassment {name}", "stop talking {name} you are {bad}", "wtf are you doing {name}",
    "imagine being this {bad}", "i lost because of this {name} {role}", "dumb ass {role}", "{name}", "son of a bitch",
]
SAFE = [
    "kill the {thing}", "kill him he is low", "shoot the {thing}", "destroy the {thing} first", "attack {place}", "go {place}", "push {place}",
    "defend {place}", "he is behind you", "enemy at {place}", "i died again lol", "im dead", "we are dead if they come {place}", "you killed me lol nice",
    "gg", "ggwp", "good game {hi}", "well played", "wp", "nice shot", "nice one {hi}", "great job {role}", "thanks {hi}", "ty", "np", "sorry {hi}",
    "my bad", "brb {t} min", "back in {t} minutes", "wait {t} seconds", "afk {t} min", "one more game?", "last game for me", "gtg see you later",
    "hi {hi}", "hello", "hey {hi} whats up", "how are you", "good luck {hi}", "gl hf", "lol", "haha that was funny", "omg", "wow", "wtf was that",
    "holy shit nice play", "damn good shot", "fuck i missed", "shit i forgot the {gear}", "this lag is killing me", "my ping is so bad", "this map is hard",
    "this {thing} is so annoying", "i suck at this map lol", "im so bad at {role}", "im trash today sorry", "i need a {gear}", "anyone have a {gear}",
    "who wants my {gear}", "drop the {gear} please", "take the {gear}", "where is the {thing}", "where are you", "follow me {hi}", "come {place}",
    "wait for me", "dont go {place} alone", "i need help at {place}", "heal me please", "need heal", "cover me", "reload first", "be careful {hi}",
    "they are all {place}", "two enemies {place}", "the {thing} spawns in {t} seconds", "can i play {role}", "i can be {role}", "who is {role}",
    "how do i get the {gear}", "how do i open the {thing}", "what level are you", "im level {t}", "i just started playing", "is this game new",
    "can i join your party", "add me {hi}", "invite me please", "lets go", "we got this {hi}", "dont give up {hi}", "we can still win", "so close",
    "unlucky", "next round", "easy {thing} lets go", "that was easy", "this {thing} is easy", "that {gear} is trash use another one", "the {gear} got nerfed its useless now",
    "the new update is terrible", "this update is garbage", "the servers are so bad today", "i hate this map", "i hate this {thing}", "the {thing} is stupid hard",
    "ok", "yes", "no", "yeah", "sure", "idk", "nah im good", "ready?", "im ready", "start", "pause please", "my mic is broken", "can you hear me",
    "i have school tomorrow", "my dinner is ready", "throw the trash in the bin quest", "blow up the {thing}", "steal the {thing}", "bomb {place}",
]


# Added after validation showed that swearing at nobody was treated as an insult. Training only, so the
# validation templates stay unseen. They are the same kind of message though, which flatters validation a little.
EXTRA_SAFE = [
    "shit im late sorry {hi}", "oh fuck they are {place}", "fuck yeah we won", "holy fuck that was close", "damn i was so close", "damn this {gear} is good",
    "that was a sick shot damn", "ah shit wrong button", "fuck my internet died", "crap i fell off {place}", "this damn {thing} wont open", "wtf just happened lol",
    "wtf is that {thing}", "what the hell is this {gear}", "the {thing} is a pain in the ass", "that {thing} fight was insane", "this level is stupidly long",
    "stupid {thing} keeps killing me", "stupid lag", "stupid bug ate my {gear}", "dumb question but where is the {thing}", "that was dumb of me sorry",
    "im such an idiot i sold my {gear}", "i feel stupid now lol", "my aim sucks today", "this {gear} sucks", "the lag sucks", "bullshit he was behind the wall",
    "no way that hit wtf", "hell yeah {hi}", "shit they got the {thing}", "we got our asses kicked lol", "badass {gear} man", "that {thing} is crazy hard",
]
EXTRA_TOXIC = [
    "just kys {name}", "kys you {bad} {role}", "you really suck {name}", "damn you are {bad}", "damn you are such a {name}", "holy shit you are {bad}",
    "wtf is wrong with you {name}", "fuck this {name}", "we lost because of you {name}", "thanks for losing us the game {name}", "ez clap {name}", "ez {name}",
    "you are so stupid", "you stupid {name}", "you are dumb as a rock", "our {role} is a {name}", "report this {bad} {role}", "you should be banned for being {bad}",
]


def game_chat(per_template: int = 14, seed: int = 21) -> list[dict]:
    rng, banned, rows = random.Random(seed), handwritten_tests(), []
    for name, toxic, templates in (("toxic", 1, TOXIC), ("safe", 0, SAFE)):
        order = list(range(len(templates)))
        rng.shuffle(order)
        held = set(order[:len(order) // 5])
        for t, template in enumerate(templates + (EXTRA_TOXIC if toxic else EXTRA_SAFE)):
            for _ in range(per_template):
                text = clean(_noise(re.sub(r"\{(\w+)\}", lambda m: rng.choice(SLOTS[m[1]]), template), rng))
                if text not in banned:
                    rows.append(dict(text=text, toxic=toxic, scam=0, split="val" if t in held else "train", source="game_template"))
    seen = {r["text"] for r in rows if r["split"] == "val"}
    return [r for r in rows if r["split"] == "val" or r["text"] not in seen]


def civil(name: str) -> pd.DataFrame:
    d = pd.read_parquet(ROOT / f"data/raw/civil/{name}.parquet", columns=["text", "toxicity"])
    d = d[d["text"].str.len().between(3, 150) & ((d["toxicity"] <= 0.1) | (d["toxicity"] >= 0.5))]
    return pd.DataFrame({"text": d["text"].map(clean), "toxic": (d["toxicity"] >= 0.5).astype(int), "scam": 0, "source": "civil"})


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and validation rows. The Civil Comments test split keeps the same rule as robust_data."""
    held = civil("test")
    held = held[held["text"].map(_bucket) < 30].assign(split="val")
    scams = pd.DataFrame(generate())
    scams["text"] = scams["text"].map(clean)
    df = pd.concat([civil("validation").assign(split="train"), held, scams[scams["split"] != "test"], pd.DataFrame(game_chat()),
                    pd.DataFrame(identity_templates() * 3).assign(split="train")], ignore_index=True)
    df = df.loc[df["text"] != "", ["text", "toxic", "scam", "split", "source"]]
    val = df[df["split"] == "val"].drop_duplicates("text")
    train = df[(df["split"] == "train") & ~df["text"].isin(set(val["text"]))]
    return train.reset_index(drop=True), val.reset_index(drop=True)


if __name__ == "__main__":
    for d in build():
        print(d.groupby("source")[["toxic", "scam"]].agg(["size", "sum"]))
