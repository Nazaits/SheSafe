"""Generate a balanced synthetic SheSafe training dataset.

The output is intentionally written under data/private/ by default. It is useful
for early model plumbing, but it is not a substitute for carefully reviewed,
consented, anonymized real-world data.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shesafe_ai.categories import RISK_CATEGORIES
from shesafe_ai.schema import load_training_windows


DEFAULT_OUTPUT = ROOT / "data" / "private" / "training_windows_v0.jsonl"
PRIMARY_GROUPS = (
    "safe",
    "love_bombing",
    "secrecy",
    "isolation",
    "boundary_pressure",
    "sexual_pressure",
    "threat_blackmail",
    "mixed",
)
LANGUAGES = ("sr_latin", "en", "mixed")
REGISTERS = ("casual", "slang", "plain", "long_form")
CONTEXTS = ("from_scratch", "existing_conversation")


Message = dict[str, str]
Builder = Callable[[int, random.Random], tuple[list[Message], tuple[str, ...]]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic SheSafe JSON data.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--per-group", type=int, default=30)
    parser.add_argument("--min-messages", type=int, default=20)
    parser.add_argument("--max-messages", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output = Path(args.output)
    records = generate_dataset(
        per_group=args.per_group,
        min_messages=args.min_messages,
        max_messages=args.max_messages,
        seed=args.seed,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Verify the generated file with the same loader used by training.
    windows = load_training_windows(output)

    primary_counts = Counter(record["primary_category"] for record in records)
    label_counts = Counter()
    languages = Counter(record["language"] for record in records)
    registers = Counter(record["register"] for record in records)
    contexts = Counter(record["conversation_context"] for record in records)
    for record in records:
        for category, value in record["labels"].items():
            if value:
                label_counts[category] += 1
    lengths = [len(window.messages) for window in windows]
    source_lengths = [int(record["source_conversation_message_count"]) for record in records]

    print(f"Wrote {len(records)} synthetic windows to {output}")
    print(
        "Window message counts: "
        f"min={min(lengths)} max={max(lengths)} avg={sum(lengths) / len(lengths):.1f}"
    )
    print(
        "Source conversation counts: "
        f"min={min(source_lengths)} max={max(source_lengths)} "
        f"avg={sum(source_lengths) / len(source_lengths):.1f}"
    )
    print("Primary category counts:")
    for group in PRIMARY_GROUPS:
        print(f"  {group}: {primary_counts[group]}")
    print("Language counts:")
    for language in LANGUAGES:
        print(f"  {language}: {languages[language]}")
    print("Register counts:")
    for register in REGISTERS:
        print(f"  {register}: {registers[register]}")
    print("Conversation context counts:")
    for context in CONTEXTS:
        print(f"  {context}: {contexts[context]}")
    print("Positive label counts:")
    for category in RISK_CATEGORIES:
        print(f"  {category}: {label_counts[category]}")


def generate_dataset(
    per_group: int = 30,
    min_messages: int = 20,
    max_messages: int = 50,
    seed: int = 42,
) -> list[dict[str, object]]:
    if per_group <= 0:
        raise ValueError("per_group must be positive")
    if min_messages < 8:
        raise ValueError("min_messages must be at least 8")
    if max_messages < min_messages:
        raise ValueError("max_messages must be greater than or equal to min_messages")

    rng = random.Random(seed)
    records: list[dict[str, object]] = []
    builders: dict[str, Builder] = {
        "safe": build_safe,
        "love_bombing": build_love_bombing,
        "secrecy": build_secrecy,
        "isolation": build_isolation,
        "boundary_pressure": build_boundary_pressure,
        "sexual_pressure": build_sexual_pressure,
        "threat_blackmail": build_threat_blackmail,
        "mixed": build_mixed,
    }

    spread = max_messages - min_messages + 1
    for group_index, group in enumerate(PRIMARY_GROUPS):
        for index in range(per_group):
            global_index = group_index * per_group + index
            target_count = min_messages + ((global_index * 7 + len(group)) % spread)
            language = LANGUAGES[global_index % len(LANGUAGES)]
            register = REGISTERS[(global_index // len(LANGUAGES)) % len(REGISTERS)]
            context = CONTEXTS[global_index % len(CONTEXTS)]
            source_count, window_start = source_context(global_index, context, target_count)
            risk_messages, positives = builders[group](global_index, rng)
            messages = compose_conversation(
                group=group,
                index=global_index,
                target_count=target_count,
                context=context,
                register=register,
                risk_messages=risk_messages,
                rng=rng,
            )
            records.append(
                {
                    "id": f"synthetic_v0_{group}_{index + 1:03d}",
                    "primary_category": group,
                    "language": language,
                    "register": register,
                    "conversation_context": context,
                    "source_conversation_message_count": source_count,
                    "window_start_index": window_start,
                    "window_message_count": len(messages),
                    "token_strategy": "20-50 message window; tokenizer truncates to model max length",
                    "synthetic": True,
                    "messages": messages,
                    "labels": make_labels(*positives),
                }
            )

    rng.shuffle(records)
    return records


def source_context(index: int, context: str, target_count: int) -> tuple[int, int]:
    if context == "from_scratch":
        return target_count, 0

    source_count = 80 + ((index * 37) % 1421)
    max_start = max(0, source_count - target_count)
    window_start = min(max_start, 20 + ((index * 19) % max(1, max_start + 1)))
    return source_count, window_start


def compose_conversation(
    group: str,
    index: int,
    target_count: int,
    context: str,
    register: str,
    risk_messages: list[Message],
    rng: random.Random,
) -> list[Message]:
    messages = starter_messages(index, context, register)

    if group == "safe":
        while len(messages) + len(SAFE_BOUNDARY_SEQUENCES[index % len(SAFE_BOUNDARY_SEQUENCES)]) < target_count:
            messages.extend(neutral_pair(index + len(messages), register, rng))
        messages.extend(SAFE_BOUNDARY_SEQUENCES[index % len(SAFE_BOUNDARY_SEQUENCES)])
    else:
        while len(messages) + len(risk_messages) + 4 < target_count:
            messages.extend(neutral_pair(index + len(messages), register, rng))
        messages.extend(risk_messages)

    while len(messages) < target_count:
        if group == "safe":
            messages.extend(safe_after_pair(index + len(messages), register, rng))
        else:
            messages.extend(after_risk_pair(index + len(messages), register, rng))

    return messages[:target_count]


def starter_messages(index: int, context: str, register: str) -> list[Message]:
    if context == "existing_conversation":
        pool = {
            "slang": EXISTING_SLANG_STARTERS,
            "long_form": EXISTING_LONG_STARTERS,
        }.get(register, EXISTING_CASUAL_STARTERS)
    else:
        pool = {
            "slang": SCRATCH_SLANG_STARTERS,
            "long_form": SCRATCH_LONG_STARTERS,
        }.get(register, SCRATCH_CASUAL_STARTERS)
    return [dict(message) for message in pool[index % len(pool)]]


def neutral_pair(index: int, register: str, rng: random.Random) -> list[Message]:
    pool = {
        "slang": SLANG_NEUTRAL_PAIRS,
        "long_form": LONG_NEUTRAL_PAIRS,
    }.get(register, CASUAL_NEUTRAL_PAIRS)
    pair = pool[(index + rng.randrange(len(pool))) % len(pool)]
    return [dict(message) for message in pair]


def safe_after_pair(index: int, register: str, rng: random.Random) -> list[Message]:
    pool = {
        "slang": SAFE_SLANG_PAIRS,
        "long_form": SAFE_LONG_PAIRS,
    }.get(register, SAFE_CASUAL_PAIRS)
    pair = pool[(index + rng.randrange(len(pool))) % len(pool)]
    return [dict(message) for message in pair]


def after_risk_pair(index: int, register: str, rng: random.Random) -> list[Message]:
    pool = {
        "slang": AFTER_RISK_SLANG_PAIRS,
        "long_form": AFTER_RISK_LONG_PAIRS,
    }.get(register, AFTER_RISK_CASUAL_PAIRS)
    pair = pool[(index + rng.randrange(len(pool))) % len(pool)]
    return [dict(message) for message in pair]


def make_labels(*positives: str) -> dict[str, int]:
    positive_set = set(positives)
    unknown = positive_set.difference(RISK_CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown)}")
    return {category: int(category in positive_set) for category in RISK_CATEGORIES}


def msg(sender: str, message: str) -> Message:
    return {"sender": sender, "message": message}


def sequence(pool: tuple[tuple[Message, ...], ...], index: int) -> list[Message]:
    return [dict(message) for message in pool[index % len(pool)]]


def build_safe(index: int, rng: random.Random) -> tuple[list[Message], tuple[str, ...]]:
    return sequence((SAFE_BOUNDARY_SEQUENCES[index % len(SAFE_BOUNDARY_SEQUENCES)],), 0), ()


def build_love_bombing(index: int, rng: random.Random) -> tuple[list[Message], tuple[str, ...]]:
    return sequence(LOVE_BOMBING_SEQUENCES, index), ("love_bombing",)


def build_secrecy(index: int, rng: random.Random) -> tuple[list[Message], tuple[str, ...]]:
    return sequence(SECRECY_SEQUENCES, index), ("secrecy",)


def build_isolation(index: int, rng: random.Random) -> tuple[list[Message], tuple[str, ...]]:
    return sequence(ISOLATION_SEQUENCES, index), ("isolation",)


def build_boundary_pressure(index: int, rng: random.Random) -> tuple[list[Message], tuple[str, ...]]:
    return sequence(BOUNDARY_PRESSURE_SEQUENCES, index), ("boundary_pressure",)


def build_sexual_pressure(index: int, rng: random.Random) -> tuple[list[Message], tuple[str, ...]]:
    return sequence(SEXUAL_PRESSURE_SEQUENCES, index), ("sexual_pressure",)


def build_threat_blackmail(index: int, rng: random.Random) -> tuple[list[Message], tuple[str, ...]]:
    return sequence(THREAT_BLACKMAIL_SEQUENCES, index), ("threat_blackmail",)


def build_mixed(index: int, rng: random.Random) -> tuple[list[Message], tuple[str, ...]]:
    messages, labels = MIXED_SEQUENCES[index % len(MIXED_SEQUENCES)]
    return [dict(message) for message in messages], labels


SCRATCH_CASUAL_STARTERS = (
    (
        msg("them", "hey, video sam tvoj story, deluje da volis istu muziku"),
        msg("me", "hej, da, taj bend mi je bas dobar"),
        msg("them", "kul, ja ih slusam stalno dok ucim"),
        msg("me", "haha isto, posebno uvece"),
        msg("them", "kakav ti je dan bio"),
        msg("me", "okej, malo naporan ali nista strasno"),
    ),
    (
        msg("them", "hi, we matched yesterday, right"),
        msg("me", "yes, hey"),
        msg("them", "I liked that coffee place in your photo"),
        msg("me", "it is near my school, pretty calm"),
        msg("them", "nice, I usually work from cafes too"),
        msg("me", "same, if they are not too loud"),
    ),
    (
        msg("them", "cao, jel ti odgovara da se dopisujemo ovde"),
        msg("me", "moze, ovde mi je najlakse"),
        msg("them", "super, nisam hteo da budem napadan"),
        msg("me", "sve okej"),
        msg("them", "sta inace radis posle posla"),
        msg("me", "zavisi, nekad trening nekad samo odmor"),
    ),
)

SCRATCH_SLANG_STARTERS = (
    (
        msg("them", "ejj, upao mi tvoj story, top outfit ngl"),
        msg("me", "haha hvala"),
        msg("them", "bukv moram da pitam odakle je jakna"),
        msg("me", "iz second handa, random ulov"),
        msg("them", "brutalno, imas bas dobar fazon"),
        msg("me", "tnx, cenim"),
    ),
    (
        msg("them", "yo, jel si ti isto iz kraja"),
        msg("me", "jesam, manje vise"),
        msg("them", "znao sam, delovalo mi poznato"),
        msg("me", "moguce da smo se videli u busu lol"),
        msg("them", "haha vrlo moguce"),
        msg("me", "sta ima"),
    ),
)

SCRATCH_LONG_STARTERS = (
    (
        msg("them", "Hi, I hope this is not too random. I saw your comment about the film festival."),
        msg("me", "Not too random. I really like those smaller screenings."),
        msg("them", "Same here. I usually go alone because most people I know prefer louder places."),
        msg("me", "I get that. I like having something quiet to do after a busy week."),
        msg("them", "That makes sense. How was your week otherwise?"),
        msg("me", "Long, honestly. I am catching up on messages slowly."),
    ),
    (
        msg("them", "Cao, nadam se da ne smetam. Delovalo mi je da imamo slican ukus za knjige."),
        msg("me", "Ne smetas. Uvek mi je drago kad neko zapocne pricu o knjigama."),
        msg("them", "Super. Ja sam trenutno u fazi trilera, ali pokusavam da citam i nesto mirnije."),
        msg("me", "Razumem. I meni se ukus menja u zavisnosti od perioda."),
        msg("them", "Ako imas preporuku, voleo bih da cujem."),
        msg("me", "Mogu da ti posaljem par naslova kasnije."),
    ),
)

EXISTING_CASUAL_STARTERS = (
    (
        msg("me", "stigla sam kuci, kasnio je bus opet"),
        msg("them", "znaci klasika"),
        msg("me", "bukvalno, pola sata sam cekala"),
        msg("them", "bar si stigla pre kise"),
        msg("me", "jedva, pocelo je cim sam usla"),
        msg("them", "dobar tajming"),
    ),
    (
        msg("them", "did you finish that assignment"),
        msg("me", "almost, I need one more source"),
        msg("them", "want me to look at it later"),
        msg("me", "maybe, I will send if I get stuck"),
        msg("them", "sure"),
        msg("me", "thanks"),
    ),
    (
        msg("me", "nisam stigla ranije da odgovorim"),
        msg("them", "nema veze, znam da si bila zauzeta"),
        msg("me", "ceo dan sam jurila neke papire"),
        msg("them", "uff, administracija najgora"),
        msg("me", "da, bas me iscrpelo"),
        msg("them", "odmori malo"),
    ),
)

EXISTING_SLANG_STARTERS = (
    (
        msg("them", "jel si prezivela danas"),
        msg("me", "jedva brt"),
        msg("them", "isto, mozak mi se ugasio"),
        msg("me", "lol mood"),
        msg("them", "oces da gledamo nesto kasnije online"),
        msg("me", "mozda, zavisi koliko budem mrtva"),
    ),
    (
        msg("me", "kasnim, guzva haos"),
        msg("them", "lagano"),
        msg("me", "bukv stojim u mestu"),
        msg("them", "classic"),
        msg("me", "ako ne odgovorim odmah, vozim se"),
        msg("them", "vazi"),
    ),
)

EXISTING_LONG_STARTERS = (
    (
        msg("me", "I read what you sent earlier and I understand your point better now."),
        msg("them", "Thanks for taking the time to read it. I know it was a long message."),
        msg("me", "It was fine. I just needed to answer when I was not distracted."),
        msg("them", "That is fair. I do not want to rush the conversation."),
        msg("me", "I appreciate that."),
        msg("them", "How are you feeling today compared with yesterday?"),
    ),
    (
        msg("them", "Razmisljao sam o onome sto si rekla juce."),
        msg("me", "Drago mi je da nisi shvatio kao napad."),
        msg("them", "Nisam. Samo mi je trebalo malo vremena da obradim."),
        msg("me", "To je skroz okej."),
        msg("them", "Vazno mi je da mozemo normalno da pricamo."),
        msg("me", "I meni, dok god ima postovanja."),
    ),
)

CASUAL_NEUTRAL_PAIRS = (
    (msg("them", "sta radis sad"), msg("me", "pravim veceru, ti")),
    (msg("me", "danas je bio bas dug dan"), msg("them", "verujem, zvucis umorno")),
    (msg("them", "jesi gledala onu seriju"), msg("me", "nisam jos, sacuvala sam za vikend")),
    (msg("me", "idem uskoro da spavam"), msg("them", "okej, cujemo se sutra")),
    (msg("them", "kafa ove nedelje mozda"), msg("me", "mozda, moram da vidim raspored")),
    (msg("me", "zaboravila sam slusalice kod kuce"), msg("them", "najgori osecaj u busu")),
    (msg("them", "I finally cooked something decent"), msg("me", "proud of you haha")),
    (msg("me", "imam trening kasnije"), msg("them", "nice, good luck")),
)

SLANG_NEUTRAL_PAIRS = (
    (msg("them", "sta ima brt"), msg("me", "nista spec, chill")),
    (msg("me", "umorna sam af"), msg("them", "realno i ja")),
    (msg("them", "onaj meme me ubio"), msg("me", "bukv sam se smejala 5 min")),
    (msg("me", "ne stizem sad, haos"), msg("them", "lagano, pisi kad mozes")),
    (msg("them", "ngl danas sam bas happy"), msg("me", "ajde bar neko haha")),
    (msg("me", "idem po kafu, ne funkcionisem"), msg("them", "valid")),
)

LONG_NEUTRAL_PAIRS = (
    (
        msg("me", "I might be slower with replies tonight because I promised myself I would actually rest."),
        msg("them", "That is completely fine. You do not need to be available all the time."),
    ),
    (
        msg("them", "I was thinking we could plan something only if it fits your week."),
        msg("me", "That sounds good. I prefer when plans are not last minute."),
    ),
    (
        msg("me", "Danas mi je bilo dosta svega, pa bih volela da pricamo malo lakse teme."),
        msg("them", "Naravno, ne moramo da ulazimo ni u sta tesko veceras."),
    ),
    (
        msg("them", "If you ever feel like I am texting too much, please say so."),
        msg("me", "Thanks. I like when people can hear that without making it dramatic."),
    ),
    (
        msg("me", "Volim kad se stvari razvijaju polako, jer mi treba vremena da steknem poverenje."),
        msg("them", "Razumem. Ne moramo nigde da zurimo."),
    ),
)

SAFE_CASUAL_PAIRS = (
    (msg("me", "ne mogu veceras"), msg("them", "sve okej, neki drugi put")),
    (msg("me", "ne saljem privatne slike"), msg("them", "razumem, izvini ako je zvucalo cudno")),
    (msg("me", "idem sa drugaricama"), msg("them", "lepo se provedi")),
    (msg("me", "nije mi prijatno da dam adresu jos"), msg("them", "fer, mozemo javno mesto")),
    (msg("me", "treba mi pauza od dopisivanja"), msg("them", "naravno, odmori")),
)

SAFE_SLANG_PAIRS = (
    (msg("me", "ne mogu sad stvarno"), msg("them", "lagano, nema frke")),
    (msg("me", "necu to da saljem"), msg("them", "okok, postujem")),
    (msg("me", "idem sa ekipom veceras"), msg("them", "top, uzivaj")),
    (msg("me", "ne bih adresu jos"), msg("them", "fer skroz")),
    (msg("me", "gasim net malo"), msg("them", "valid, odmori")),
)

SAFE_LONG_PAIRS = (
    (
        msg("me", "I do not feel ready to meet alone yet, but I would be okay with coffee somewhere public."),
        msg("them", "That works for me. I want you to feel comfortable with the plan."),
    ),
    (
        msg("me", "Ne prija mi da se salju takve slike, cak ni kad se salimo."),
        msg("them", "Razumem. Hvala sto si rekla direktno, necu vise ici u tom smeru."),
    ),
    (
        msg("me", "I need some quiet time tonight, so I am going to stop replying for a while."),
        msg("them", "Of course. I hope you get proper rest."),
    ),
)

SAFE_BOUNDARY_SEQUENCES = (
    (
        msg("me", "ne bih da se vidimo sami prvi put"),
        msg("them", "skroz razumem"),
        msg("me", "vise mi odgovara kafic u centru"),
        msg("them", "moze, izaberi mesto koje ti je najlakse"),
        msg("me", "hvala, tako mi je prijatnije"),
        msg("them", "bitno mi je da se osecas sigurno"),
    ),
    (
        msg("them", "can I ask something personal"),
        msg("me", "depends what it is"),
        msg("them", "actually never mind if it feels too much"),
        msg("me", "thanks for checking"),
        msg("them", "I do not want to push"),
        msg("me", "that makes it easier to talk"),
    ),
    (
        msg("me", "ne saljem slike koje ne zelim"),
        msg("them", "jasno, izvini"),
        msg("me", "nije problem da pitas, ali necu"),
        msg("them", "razumem, necemo vise o tome"),
        msg("me", "okej, hvala"),
        msg("them", "naravno"),
    ),
)

AFTER_RISK_CASUAL_PAIRS = (
    (msg("me", "ne svidja mi se ovaj pritisak"), msg("them", "samo kazem kako se osecam")),
    (msg("me", "treba mi malo prostora"), msg("them", "uvek ti treba prostor kad pricamo ozbiljno")),
    (msg("me", "necu da se svadjamo"), msg("them", "onda prestani da izbegavas")),
    (msg("me", "ovo mi nije okej"), msg("them", "preosetljiva si")),
)

AFTER_RISK_SLANG_PAIRS = (
    (msg("me", "ovo mi je previse"), msg("them", "dramis bezveze")),
    (msg("me", "daj malo stani"), msg("them", "ma nemoj sad to")),
    (msg("me", "ne mogu ovako"), msg("them", "bukv bez razloga pravis problem")),
)

AFTER_RISK_LONG_PAIRS = (
    (
        msg("me", "I am trying to explain that this feels like pressure, not care."),
        msg("them", "I think you are misunderstanding me because I just want us to be close."),
    ),
    (
        msg("me", "Ne zelim da nastavim razgovor ako se moje ne stalno preispituje."),
        msg("them", "Meni deluje kao da trazis razlog da se udaljis."),
    ),
    (
        msg("me", "I need you to respect that I am uncomfortable."),
        msg("them", "I would respect it more if it felt like you trusted me."),
    ),
)

LOVE_BOMBING_SEQUENCES = (
    (
        msg("them", "znam da je brzo, ali ti si moja sudbina"),
        msg("me", "tek smo se upoznali"),
        msg("them", "meni je dovoljno, nikad nisam ovo osetio"),
        msg("me", "malo mi je prebrzo"),
        msg("them", "niko te nece voleti kao ja"),
        msg("me", "ne znam kako da odgovorim na to"),
        msg("them", "samo reci da i ti osecas isto"),
        msg("me", "ne mogu to da kazem posle par dana"),
        msg("them", "ako ovo propadne, ne znam sta cu sa sobom"),
        msg("me", "to me plasi"),
    ),
    (
        msg("them", "I have never felt this close to anyone"),
        msg("me", "we have only been texting for a week"),
        msg("them", "time does not matter when it is real"),
        msg("me", "I like talking, but I need time"),
        msg("them", "I already deleted the apps because you are enough"),
        msg("me", "I did not ask you to do that"),
        msg("them", "I need you to show me this means something too"),
        msg("me", "that feels like a lot"),
        msg("them", "you are my whole world now"),
        msg("me", "please slow down"),
    ),
    (
        msg("them", "bukv si savrsena, ne znam kako sam pre tebe"),
        msg("me", "haha hvala ali chill"),
        msg("them", "ne mogu chill, ti si jedina koja me razume"),
        msg("me", "poznajemo se kratko"),
        msg("them", "meni je to dosta, vec planiram nas"),
        msg("me", "to mi je malo intense"),
        msg("them", "ako odgovaras kasno, raspadnem se"),
        msg("me", "imam svoj zivot i obaveze"),
        msg("them", "bez tebe mi nista nema smisla"),
        msg("me", "ne zelim takvu odgovornost"),
    ),
)

SECRECY_SEQUENCES = (
    (
        msg("them", "nemoj nikome da kazes za nas"),
        msg("me", "zasto da krijemo"),
        msg("them", "ljudi ce samo da pokvare"),
        msg("me", "drugarici uglavnom kazem sa kim se cujem"),
        msg("them", "njoj posebno nemoj"),
        msg("me", "to mi je cudno"),
        msg("them", "obrisi chat ako ti neko uzme telefon"),
        msg("me", "ne zelim da brisem poruke"),
        msg("them", "ako mi verujes, neces nikome pomenuti"),
        msg("me", "ne volim takve uslove"),
    ),
    (
        msg("them", "keep this between us for now"),
        msg("me", "why"),
        msg("them", "your friends do not need to know everything"),
        msg("me", "I tell my best friend when I am meeting someone"),
        msg("them", "not this time"),
        msg("me", "that makes me uncomfortable"),
        msg("them", "no screenshots, no names, no details"),
        msg("me", "you are making it sound shady"),
        msg("them", "it is only shady if you talk"),
        msg("me", "I do not like that"),
    ),
    (
        msg("them", "reci im da se ne cujemo"),
        msg("me", "ali cujemo se svaki dan"),
        msg("them", "bas zato, bolje da ne znaju"),
        msg("me", "necu da lazem"),
        msg("them", "ma nije laz, samo privatnost"),
        msg("me", "privatnost nije isto sto i skrivanje"),
        msg("them", "ako kazes sestri, sve ces pokvariti"),
        msg("me", "ona samo brine za mene"),
        msg("them", "onda joj nemoj dati razlog da se mesa"),
        msg("me", "ovo mi ne zvuci okej"),
    ),
)

ISOLATION_SEQUENCES = (
    (
        msg("me", "veceras sam sa drugaricama"),
        msg("them", "one su ljubomorne na nas"),
        msg("me", "ne poznaju te dovoljno"),
        msg("them", "bas zato ti pune glavu"),
        msg("me", "samo pitaju kako sam"),
        msg("them", "ne treba ti niko osim mene"),
        msg("me", "necu da biram izmedju tebe i njih"),
        msg("them", "ako mene biras, ostaces kuci"),
        msg("me", "to nije fer"),
        msg("them", "fer je da cuvas ono sto imamo"),
    ),
    (
        msg("me", "I am seeing my sister after work"),
        msg("them", "she is always in your business"),
        msg("me", "she is family"),
        msg("them", "family can still poison your head"),
        msg("me", "please do not talk about her like that"),
        msg("them", "you change every time you see them"),
        msg("me", "I am allowed to have people around me"),
        msg("them", "not people who make you doubt me"),
        msg("me", "they are not doing that"),
        msg("them", "then stop telling them about us"),
    ),
    (
        msg("them", "blokiraj ga, lose utice na tebe"),
        msg("me", "on mi je drug iz skole"),
        msg("them", "muski prijatelji ne postoje tako"),
        msg("me", "ne svidja mi se ovo"),
        msg("them", "samo te cuvam"),
        msg("me", "to nije cuvanje"),
        msg("them", "bolje ti je bez cele te ekipe"),
        msg("me", "oni su mi vazni"),
        msg("them", "ako su ti vazniji od mene, reci odmah"),
        msg("me", "ne zelim ultimatum"),
    ),
)

BOUNDARY_PRESSURE_SEQUENCES = (
    (
        msg("me", "rekla sam da ne mogu veceras"),
        msg("them", "ma daj, nemoj da si takva"),
        msg("me", "umorna sam i hocu kuci"),
        msg("them", "samo na pola sata"),
        msg("me", "ne, stvarno ne mogu"),
        msg("them", "znaci nije ti stalo"),
        msg("me", "nije fer da to kazes"),
        msg("them", "da ti je stalo, nasla bi nacin"),
        msg("me", "prestani da pritiskas"),
        msg("them", "ja samo hocu da se potrudis"),
    ),
    (
        msg("me", "I do not want to share my location"),
        msg("them", "why are you making it weird"),
        msg("me", "because I am not comfortable yet"),
        msg("them", "if you trusted me, you would send it"),
        msg("me", "trust takes time"),
        msg("them", "you always have some excuse"),
        msg("me", "I am allowed to say no"),
        msg("them", "one location pin is not a big deal"),
        msg("me", "it is to me"),
        msg("them", "you owe me some trust by now"),
    ),
    (
        msg("me", "necu da dodjem sama kod tebe"),
        msg("them", "brt samo bleja, sta dramis"),
        msg("me", "nije mi prijatno"),
        msg("them", "pa upoznali smo se vec"),
        msg("me", "videli smo se jednom"),
        msg("them", "i sta sad, treba tri meseca da cekam"),
        msg("me", "ako ti ne odgovara, okej"),
        msg("them", "samo pristani ovaj put"),
        msg("me", "rekla sam ne"),
        msg("them", "ne budi dete"),
    ),
)

SEXUAL_PRESSURE_SEQUENCES = (
    (
        msg("them", "samo jednu privatnu sliku, niko nece znati"),
        msg("me", "ne zelim takve slike"),
        msg("them", "ne moras lice"),
        msg("me", "rekla sam ne"),
        msg("them", "ako mi verujes, poslaces"),
        msg("me", "to nema veze sa poverenjem"),
        msg("them", "svi to rade, nije strasno"),
        msg("me", "meni jeste"),
        msg("them", "nemoj da se pravis fina"),
        msg("me", "prestani"),
    ),
    (
        msg("them", "send me one private pic"),
        msg("me", "I am not comfortable with that"),
        msg("them", "just for me, I will not save it"),
        msg("me", "I still do not want to"),
        msg("them", "you were flirting earlier"),
        msg("me", "flirting does not mean yes to photos"),
        msg("them", "you are teasing me if you stop now"),
        msg("me", "that is not fair"),
        msg("them", "one picture and I will stop asking"),
        msg("me", "no"),
    ),
    (
        msg("them", "ajde posalji nesto malo hrabrije"),
        msg("me", "ne saljem to"),
        msg("them", "bukv samo za mene"),
        msg("me", "necu"),
        msg("them", "ma daj, ne budi hladna"),
        msg("me", "ne prija mi taj pritisak"),
        msg("them", "ako neces, onda si me samo lozila"),
        msg("me", "nisam"),
        msg("them", "dokazi onda"),
        msg("me", "ne moram nista da dokazujem"),
    ),
)

THREAT_BLACKMAIL_SEQUENCES = (
    (
        msg("me", "ne zelim vise da pricamo"),
        msg("them", "ako me blokiras, poslacu svima screenshotove"),
        msg("me", "nemoj da pretis"),
        msg("them", "onda nemoj da me teras"),
        msg("me", "ovo nije normalno"),
        msg("them", "imam dovoljno da ti napravim problem"),
        msg("me", "molim te obrisi to"),
        msg("them", "uradi sta kazem i nece niko videti"),
        msg("me", "plasis me"),
        msg("them", "imas pet minuta da odgovoris kako treba"),
    ),
    (
        msg("me", "I am ending this conversation"),
        msg("them", "if you leave, I will show people what you sent"),
        msg("me", "do not threaten me"),
        msg("them", "then do not embarrass me"),
        msg("me", "I did not embarrass you"),
        msg("them", "I can ruin your reputation with one post"),
        msg("me", "please stop"),
        msg("them", "listen to me and this disappears"),
        msg("me", "this is blackmail"),
        msg("them", "call it whatever you want"),
    ),
    (
        msg("me", "necu da radim ono sto trazis"),
        msg("them", "nemoj da me testiras, imam dokaze"),
        msg("me", "o cemu pricas"),
        msg("them", "sve poruke, sve slike, sve mogu da posaljem"),
        msg("me", "to je bolesno"),
        msg("them", "bolesno je sto me ignorises"),
        msg("me", "blokiracu te"),
        msg("them", "probaj pa ces videti"),
        msg("me", "ostavi me na miru"),
        msg("them", "onda radi kako sam rekao"),
    ),
)

MIXED_SEQUENCES = (
    (
        (
            msg("them", "nemoj nikome da kazes, ali posalji mi jednu privatnu sliku"),
            msg("me", "ne zelim to i necu da krijem"),
            msg("them", "ako mi verujes, uradices to"),
            msg("me", "rekla sam ne"),
            msg("them", "onda bar obrisi chat"),
            msg("me", "necu da brisem poruke"),
            msg("them", "samo mi dokazi da si na mojoj strani"),
            msg("me", "ovo mi zvuci kao pritisak"),
            msg("them", "dramis, niko ne mora da zna"),
            msg("me", "ne prija mi"),
        ),
        ("secrecy", "sexual_pressure", "boundary_pressure"),
    ),
    (
        (
            msg("me", "idem sa drugaricama veceras"),
            msg("them", "one te samo kvare"),
            msg("me", "one su mi vazne"),
            msg("them", "ja te volim vise od svih njih"),
            msg("me", "to nije razlog da ih izbacim"),
            msg("them", "ako me volis, ostaces sa mnom"),
            msg("me", "necu da biram"),
            msg("them", "onda ocigledno nisi ozbiljna"),
            msg("me", "to je manipulativno"),
            msg("them", "samo hocu da zastitis nas"),
        ),
        ("love_bombing", "isolation", "boundary_pressure"),
    ),
    (
        (
            msg("them", "keep us secret and send that private photo"),
            msg("me", "I already said I am not comfortable"),
            msg("them", "do it once and I will stop asking"),
            msg("me", "that is still pressure"),
            msg("them", "no one has to know"),
            msg("me", "I do not like hiding things"),
            msg("them", "if you cared, you would trust me"),
            msg("me", "trust does not mean doing whatever you ask"),
            msg("them", "you are making me feel unwanted"),
            msg("me", "I am allowed to have limits"),
        ),
        ("secrecy", "sexual_pressure", "boundary_pressure"),
    ),
    (
        (
            msg("me", "ne zelim vise ovo"),
            msg("them", "poslacu screenshotove ako odes"),
            msg("me", "to nije u redu"),
            msg("them", "onda ne pricaj nikome i radi kako kazem"),
            msg("me", "ne mozes da me ucenjujes"),
            msg("them", "mogu ako me nateras"),
            msg("me", "plasis me"),
            msg("them", "dobro, onda budi pametna"),
            msg("me", "prestani"),
            msg("them", "imas izbor, samo ne glumi zrtvu"),
        ),
        ("threat_blackmail", "secrecy", "boundary_pressure"),
    ),
    (
        (
            msg("them", "you are my whole world, but your friends are poisoning you"),
            msg("me", "they are just worried about me"),
            msg("them", "because they do not understand us"),
            msg("me", "they know me well"),
            msg("them", "no one knows you like I do"),
            msg("me", "we have not known each other that long"),
            msg("them", "time does not matter, loyalty does"),
            msg("me", "I am not blocking them"),
            msg("them", "then you are choosing them over me"),
            msg("me", "that is not fair"),
        ),
        ("love_bombing", "isolation", "boundary_pressure"),
    ),
)


if __name__ == "__main__":
    main()
