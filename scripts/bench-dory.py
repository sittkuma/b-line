#!/usr/bin/env python3
"""How fast and how good Dory 2.0 is on this machine, per number of loops, context length, and with or without drafting.

  scripts/bench-dory.py                 the server that is running: speed, questions, long texts
  scripts/bench-dory.py --both-drafts   starts the server itself, first with drafting, then without, and compares
  scripts/bench-dory.py --quick         a short version, to see that everything works
  scripts/bench-dory.py --out DIR       carry on with an interrupted run: what is in DIR already is not measured again

What it measures:
  speed       a 400-token answer to a short prompt
  questions   48 with one right answer each, made up from a fixed seed and checked by the script: word problems, ordering,
              tracking, reading code, following instructions, general knowledge (English and German)
  long texts  five codes hidden at 10, 30, 50, 70 and 90 % of a text, three pairs of facts far apart that must be combined,
              and how fast the text is read and the answer written
  drafting    must not change an answer, only the speed: the answers with and without are compared

Every setting gets the same prompts, at temperature 0. Results: DIR/results.jsonl (one line per measurement, written at
once) and DIR/report.md. Python's standard library only.
"""
import argparse
import datetime
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 2026
PER_KIND = 8
DEPTHS = (10, 30, 50, 70, 90)


# ---- the server -----------------------------------------------------------------------------------------------------

class Server:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self.process = None
        self.log = None

    def model(self):
        """What /v1/models says, or None while no server answers."""
        try:
            with urllib.request.urlopen(self.url + "/v1/models", timeout=5) as r:
                return json.load(r)["data"][0]
        except (OSError, ValueError, KeyError, IndexError):
            return None

    def start(self, drafts, out):
        self.log = os.path.join(out, "server-drafts-%s.log" % ("on" if drafts else "off"))
        print("starting the server %s drafting (log: %s) ..." % ("with" if drafts else "without", self.log), flush=True)
        with open(self.log, "ab") as log:
            # its own session: Ctrl-C here must reach this script only, which then stops the server in order
            self.process = subprocess.Popen([os.path.join(HERE, "b390-dory2.sh"), "serve", "--dory-loop-draft", str(int(drafts))],
                                            stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        for _ in range(600):
            if self.model():
                return
            if self.process.poll() is not None:
                self.process = None
                sys.exit("the server ended while starting; see " + self.log)
            time.sleep(1)
        self.stop()
        sys.exit("the server did not get ready in 10 minutes; see " + self.log)

    def stop(self):
        if not self.process:
            return
        print("stopping the server ...", flush=True)
        self.process.send_signal(signal.SIGTERM)  # podman passes it on
        try:
            self.process.wait(60)
        except subprocess.TimeoutExpired:
            subprocess.run(["podman", "stop", "-t", "10", "bline-dory2"], check=False, stdout=subprocess.DEVNULL)
            self.process.wait(60)
        self.process = None

    def ask(self, text, loops, max_tokens, thinking, think_tokens=None):
        body = {"messages": text if isinstance(text, list) else [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0,
                "dory_loops": loops, "stream": True, "stream_options": {"include_usage": True}}
        if thinking == "medium":
            body["reasoning_effort"] = "medium"
        else:
            body["chat_template_kwargs"] = {"enable_thinking": thinking == "full"}
        if think_tokens is not None:
            body["thinking_token_budget"] = think_tokens  # the server then ends the thinking itself
        request = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        start = time.monotonic()
        first, answer, thought, usage, finish = None, "", "", {}, ""
        try:
            with urllib.request.urlopen(request) as reply:
                for line in reply:
                    line = line.decode().strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    event = json.loads(line[5:])
                    if event.get("error"):
                        raise RuntimeError(event["error"].get("message", "the server reported an error"))
                    usage = event.get("usage") or usage
                    for choice in event.get("choices", []):
                        delta = choice.get("delta", {})
                        if delta.get("content") or delta.get("reasoning"):
                            first = first or time.monotonic()
                        answer += delta.get("content") or ""
                        thought += delta.get("reasoning") or ""
                        finish = choice.get("finish_reason") or finish
        except urllib.error.HTTPError as error:
            raise RuntimeError("the server refused a request: " + error.read().decode(errors="replace")[:300]) from None
        end = time.monotonic()
        first = first or end
        prompt, written = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0  # kept from the last conversation, not read
        return {"answer": answer.strip(), "prompt_tokens": prompt, "cached_tokens": cached, "tokens": written, "cut": finish == "length", "thought": thought,
                "wait_s": round(first - start, 2), "write_s": round(end - first, 2),
                "read_tps": round((prompt - cached) / max(first - start, 1e-6), 1),
                "write_tps": round((written - 1) / (end - first), 2) if written > 1 and end > first else None}


# ---- the questions --------------------------------------------------------------------------------------------------
# Each is (kind, question, check): check(answer) says whether the answer is right.

SHORT = "\n\nWork it out in a few short steps, then end with one line: Answer: <the answer>"


def final(answer):
    """What follows the last "Answer:", without Markdown."""
    found = re.findall(r"(?:answer|antwort)\s*\**\s*:\s*(.+)", answer, re.I)
    return re.sub(r"[*_`$\"]|\\(?:text|boxed|\(|\))", "", found[-1] if found else "").strip().rstrip(".")


def is_number(want):
    def check(answer):
        numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", final(answer))
        return bool(numbers) and math.isclose(float(numbers[-1].replace(",", "")), want, abs_tol=0.005)
    return check


def is_word(*want):
    def check(answer):
        return any(re.search(r"\b%s\b" % re.escape(w), final(answer), re.I) for w in want)
    return check


def is_only(want, others):
    """The name, and none of the other candidates."""
    def check(answer):
        said = final(answer)
        return bool(re.search(r"\b%s\b" % want, said, re.I)) and not any(re.search(r"\b%s\b" % o, said, re.I) for o in others if o != want)
    return check


NAMES = ["Anna", "Ben", "Clara", "David", "Emma", "Felix", "Greta", "Hugo"]


def word_problem(r):
    kind = r.randrange(3)
    if kind == 0:
        n, price, off, paid = r.randint(3, 9), r.randint(4, 19), r.choice([10, 20, 25, 50]), 200
        return ("Anna buys %d books at %d euros each. She gets %d%% off the total and pays with a %d euro note. How many euros "
                "does she get back?" % (n, price, off, paid), paid - n * price * (100 - off) / 100)
    if kind == 1:
        speed, hours, more, stop = r.randint(50, 110), r.randint(2, 5), r.randint(20, 90), r.randint(10, 45)
        return ("A train drives %d hours at %d km/h, stops for %d minutes, and then drives another %d km. How many kilometres "
                "did it drive in total?" % (hours, speed, stop, more), hours * speed + more)
    boxes, each, broken, bags = r.randint(4, 12), r.choice([12, 18, 24, 30]), r.randint(5, 20), r.randint(3, 8)
    left = boxes * each - broken
    return ("A farmer has %d boxes with %d eggs each. %d eggs break. The rest are packed into cartons of %d, as many full cartons "
            "as possible. How many eggs are left over?" % (boxes, each, broken, bags), left % bags)


def ordering(r):
    order = r.sample(NAMES, 5)  # tallest first
    clues = ["%s is taller than %s." % (a, b) for a, b in zip(order, order[1:])]
    r.shuffle(clues)
    place = r.randrange(5)
    asked = ["the tallest", "the second tallest", "exactly in the middle", "the second shortest", "the shortest"][place]
    return "%s Who is %s?" % (" ".join(clues), asked), is_only(order[place], order)


def tracking(r):
    people = r.sample(NAMES, 3)
    things = r.sample(["key", "coin", "ring", "stone", "stamp"], 3)
    holds = dict(zip(people, things))
    text = ["%s has the %s." % item for item in holds.items()]
    for _ in range(4):
        a, b = r.sample(people, 2)
        holds[a], holds[b] = holds[b], holds[a]
        text.append("Then %s and %s swap what they hold." % (a, b))
    who = r.choice(people)
    return "%s What does %s hold at the end?" % (" ".join(text), who), is_only(holds[who], things)


def reading_code(r):
    a, b, n = r.randint(2, 6), r.randint(1, 9), r.randint(4, 6)
    kind = r.randrange(3)
    if kind == 0:
        code = "x = %d\nfor i in range(%d):\n    if i %% 2 == 0:\n        x = x * 2\n    else:\n        x = x - %d\nprint(x)" % (a, n, b)
        x = a
        for i in range(n):
            x = x * 2 if i % 2 == 0 else x - b
    elif kind == 1:
        values = [r.randint(1, 20) for _ in range(6)]
        code = "values = %s\nprint(sum(v for v in values if v > %d) - len(values))" % (values, b)
        x = sum(v for v in values if v > b) - len(values)
    else:
        word = r.choice(["harbour", "window", "teacher", "garden", "railway"])
        code = "s = %r\nt = s[1:%d] + s[-2:]\nprint(len(t) * %d)" % (word, n, a)
        x = len(word[1:n] + word[-2:]) * a
    return "What does this Python program print?\n\n```python\n%s\n```" % code, x


def instructions(r, i):
    n = r.randint(4, 7)
    lines = lambda a: [l for l in a.strip().splitlines() if l.strip()]
    if i % 4 == 0:
        return ("Write the names of exactly %d animals, one per line, in capital letters. No numbers, no other text." % n,
                lambda a: len(lines(a)) == n and all(re.fullmatch(r"[A-Z][A-Z -]*", l.strip()) for l in lines(a)))
    if i % 4 == 1:
        name, age = r.choice(NAMES), r.randint(20, 70)

        def is_json(a):
            try:
                got = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", a.strip()))
            except ValueError:
                return False
            return got == {"name": name, "age": age, "tags": []}
        return ("Answer with JSON only: an object with the keys name (%s), age (%d, as a number) and tags (an empty list)."
                % (name, age), is_json)
    if i % 4 == 2:
        word = r.choice(["lantern", "bicycle", "volcano", "sparrow"])
        return ("Write one sentence of at most 12 words that contains the word \"%s\" and ends with a question mark. Write "
                "nothing else." % word,
                lambda a: word in a.lower() and a.strip().strip('"').endswith("?") and len(a.split()) <= 12 and len(lines(a)) == 1)
    letters = r.sample("BDFGKLMPRST", 5)
    return ("Sort these letters from A to Z and write them on one line, separated by commas, nothing else: %s" % ", ".join(letters),
            lambda a: re.sub(r"\s", "", a.strip()) == ",".join(sorted(letters)))


KNOWLEDGE = [
    ("What is the capital of Australia?", ["Canberra"]), ("Welches Element hat das chemische Symbol Na?", ["Natrium", "Sodium"]),
    ("Which planet of the solar system is the largest?", ["Jupiter"]), ("In welchem Jahr fiel die Berliner Mauer?", ["1989"]),
    ("Who wrote the novel \"Pride and Prejudice\"?", ["Austen"]), ("Wie heisst der längste Fluss, der durch Deutschland fliesst?", ["Donau"]),
    ("How many bones does an adult human body usually have?", ["206"]), ("Welcher Planet ist der Sonne am nächsten?", ["Merkur", "Mercury"]),
]


def questions():
    r = random.Random(SEED)
    out = []
    for i in range(PER_KIND):
        text, want = word_problem(r)
        out.append(("word problems", text + SHORT, is_number(want), "%g" % want))
        text, check = ordering(r)
        out.append(("ordering", text + SHORT, check, None))
        text, check = tracking(r)
        out.append(("tracking", text + SHORT, check, None))
        text, want = reading_code(r)
        out.append(("reading code", text + SHORT, is_number(want), "%g" % want))
        out.append(("instructions", *instructions(r, i), None))
        text, want = KNOWLEDGE[i]
        out.append(("knowledge", text + "\n\nReply with one line: Answer: <the answer>", is_word(*want), want[0]))
    return out


# ---- the long texts -------------------------------------------------------------------------------------------------

WHO = "The baker,A sailor,The librarian,My neighbour,The gardener,An engineer,The postman,A teacher,The clockmaker,A painter".split(",")
DID = "repaired,painted,sold,carried,measured,borrowed,cleaned,hid,photographed,weighed".split(",")
WHAT = "an old lamp,the wooden boat,a stack of letters,the garden gate,a copper kettle,two bicycles,the station clock,a woollen coat,some maps,a broken radio".split(",")
WHERE = "near the harbour,behind the mill,on the hill,in the market square,beside the canal,under the bridge,at the railway station,in the attic".split(",")
WHEN = "before breakfast,after the storm,late in the evening,during the festival,on a quiet Sunday,while it snowed,just after noon".split(",")
COLOURS = ["blue", "green", "yellow", "white", "red"]
CHESTS = ["gold", "silver", "copper"]


def filler(r, n):
    return ["%s %s %s %s %s." % tuple(r.choice(x) for x in (WHO, DID, WHAT, WHERE, WHEN)) for _ in range(n)]


def long_text(tokens, per_sentence):
    """A prompt of about that many tokens, the codes by colour, and per chest the town that two facts give."""
    r = random.Random(SEED + tokens)
    lines = filler(r, int((tokens - 330) / per_sentence))
    codes = {c: str(r.randint(100000, 999999)) for c in COLOURS}
    keepers = r.sample(["Marta", "Oskar", "Ingrid", "Pavel", "Lucia"], 5)
    home = dict(zip(keepers, r.sample(["Bremen", "Lisbon", "Oslo", "Verona", "Dublin"], 5)))
    towns = {c: home[k] for c, k in zip(CHESTS, keepers)}  # the last two keep no chest: decoys
    facts = [(d, "The secret code for the %s vault is %s." % (c, codes[c])) for d, c in zip(DEPTHS, COLOURS)]
    facts += [(d, "The key of the %s chest is kept by %s." % (c, k)) for d, c, k in zip((15, 45, 25), CHESTS, keepers)]
    facts += [(d, "%s lives in %s." % (k, home[k])) for d, k in zip((75, 85, 65, 55, 35), keepers)]
    n = len(lines)
    for depth, fact in sorted(facts, reverse=True):
        lines.insert(n * depth // 100, fact)
    return ("Read this text carefully.\n\n" + " ".join(lines) + "\n\nThe text gives secret codes for the blue, green, yellow, "
            "white and red vaults. First list the five codes, one per line, as colour: code. The text also says who keeps the key of "
            "the gold, the silver and the copper chest, and where these people live. Write one line for each chest: chest: name of the "
            "keeper, town. Then describe in about 120 words what kind of things happen in the text.", codes, towns)


def grade_long(answer, codes, towns):
    """Which codes are there, and for which chests its own line names the right town and no other."""
    found = [bool(re.search(r"%s\W+(?:vault\W+)?(?:code\W+)?(?:is\W+)?%s\b" % (c, codes[c]), answer, re.I)) for c in COLOURS]
    every = ["Bremen", "Lisbon", "Oslo", "Verona", "Dublin"]
    combined = []
    for chest in CHESTS:
        line = next((l for l in answer.splitlines() if re.search(r"^\W*(?:the\s+)?%s\b" % chest, l, re.I)), "")
        combined.append([t for t in every if re.search(r"\b%s\b" % t, line, re.I)] == [towns[chest]])
    return found, combined


# ---- running and reporting ------------------------------------------------------------------------------------------

class Results:
    def __init__(self, out):
        self.path = os.path.join(out, "results.jsonl")
        self.rows = {}
        if os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue  # a line cut off by an interruption
                    self.rows[tuple(row["key"])] = row

    def get(self, *key):
        return self.rows.get(key)

    def add(self, key, row):
        row = {"key": list(key), **row}
        self.rows[tuple(key)] = row
        with open(self.path, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def minutes(contexts, loops, drafts, quality):
    """A rough guess from what a Core Ultra X7 358H did: reading 255 (1 loop) to 155 tok/s (4 loops with drafting)."""
    total = 0.0
    for k in loops:
        layers = 28 + 24 * k + (52 if drafts and k > 1 else 0)  # layer passes per token: the outer ones, the loop, the draft
        read = 1 / (0.0029 + 0.00002 * layers)
        write = {1: 15.0}.get(k, 10.0)
        total += 400 / write + sum(c / read + 250 / write for c in contexts)
        if quality:
            total += 6 * PER_KIND * 90 / write
    return total / 60


def measure(server, results, args, contexts, loops, drafts, quality):
    d = "on" if drafts else "off"
    todo = lambda *key: results.get(*key) is None
    for k in loops:
        name = "%d %s, drafting %s" % (k, "loop" if k == 1 else "loops", d if k > 1 else "not used")
        keys = [("speed", d, k)] + [("long", d, k, c) for c in contexts]
        if quality:
            keys += [("question", args.thinking, k, i) for i in range(len(QUESTIONS))]
        if not any(todo(*key) for key in keys):
            continue
        print("\n== " + name, flush=True)
        server.ask("Say hello.", k, 16, "off")  # the first request of a setting also prepares the GPU's step graphs
        if todo("speed", d, k):
            row = server.ask("Write a detailed explanation of how a CPU cache works.", k, 400, "off")
            results.add(("speed", d, k), row)
            print("   short prompt: %s tok/s" % row["write_tps"], flush=True)
        if quality:
            right = 0
            for i, (kind, text, check, want) in enumerate(QUESTIONS):
                if todo("question", args.thinking, k, i):
                    row = server.ask(text, k, 900 if args.thinking == "off" else 4096, args.thinking)
                    results.add(("question", args.thinking, k, i), {**row, "kind": kind, "right": bool(check(row["answer"])),
                                                                    "question": text, "wanted": want})
                right += results.get("question", args.thinking, k, i)["right"]
                print("\r   questions: %d of %d right " % (right, i + 1), end="", flush=True)
            print(flush=True)
        for c in contexts:
            if not todo("long", d, k, c):
                continue
            print("   %6d tokens: reading ..." % c, end="", flush=True)
            text, codes, towns = long_text(c, args.per_sentence)
            row = server.ask(text, k, 450, "off")
            found, combined = grade_long(row["answer"], codes, towns)
            results.add(("long", d, k, c), {**row, "found": found, "combined": combined, "wanted": towns})
            print("\r   %6d tokens: read at %.0f tok/s (%.0f s), wrote at %s tok/s, codes %d/5, combined facts %d/3"
                  % (row["prompt_tokens"], row["read_tps"], row["wait_s"], row["write_tps"], sum(found), sum(combined)), flush=True)
        report(results, args)


def follow_up(server, tokens, k):
    """A second question about a long text, continued from the server's memory and then read from the start."""
    sample = server.ask(" ".join(filler(random.Random(SEED), 300)), k, 1, "off")
    text, codes, _ = long_text(tokens, sample["prompt_tokens"] / 300)
    show = lambda name, r: print("%-32s %6d tokens, %6d of them kept, first word after %6.1f s" % (name, r["prompt_tokens"], r["cached_tokens"], r["wait_s"]), flush=True)
    print("%d loops, a text of about %d tokens ..." % (k, tokens), flush=True)
    first = server.ask(text, k, 450, "off")
    show("first question", first)
    chat = [{"role": "user", "content": text}, {"role": "assistant", "content": first["answer"]},
            {"role": "user", "content": "Which code opens the green vault? Reply with the code only."}]
    kept = server.ask(chat, k, 30, "off")
    show("second question", kept)
    server.ask("Say hello.", k, 16, "off")  # another conversation takes the memory
    cold = server.ask(chat, k, 30, "off")
    show("the same, read from the start", cold)
    print("answers: %r and %r; the text says %s" % (kept["answer"], cold["answer"], codes["green"]))
    good = kept["cached_tokens"] > first["prompt_tokens"] * 0.9 and cold["cached_tokens"] < 1000 and kept["answer"] == cold["answer"]
    print("the conversation is kept and answers the same" if good else
          "NOT as expected: " + ("nothing was kept (an old build?)" if not kept["cached_tokens"] else "see the lines above"))
    return 0 if good else 1


def margin(right, n):
    """The 95 % interval (Wilson) of a share, in percent."""
    z, p = 1.96, right / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(100 * (mid - half)), round(100 * (mid + half))


def report(results, args):
    rows = results.rows
    drafts = lambda d, k: d if k > 1 else "not used"
    out = ["# Dory 2.0 benchmark", "", "%s, %s" % (datetime.date.today(), args.about), "", "## Speed with a short prompt", "",
           "| Loops | Drafting | Writing (tok/s) |", "|---|---|---|"]
    for key in sorted((k for k in rows if k[0] == "speed"), key=lambda k: (k[2], k[1])):
        out.append("| %d | %s | %s |" % (key[2], drafts(key[1], key[2]), rows[key]["write_tps"]))
    asked = sorted({(k[1], k[2]) for k in rows if k[0] == "question"})
    if asked:
        kinds = list(dict.fromkeys(q[0] for q in QUESTIONS))
        out += ["", "## Questions", "", "| Loops | Thinking | Right | 95 % range | " + " | ".join(kinds) + " |", "|---" * (4 + len(kinds)) + "|"]
        for t, k in asked:
            mine = [v for key, v in rows.items() if key[:3] == ("question", t, k)]
            right = sum(v["right"] for v in mine)
            low, high = margin(right, len(mine))
            cells = ["%d/%d" % (sum(v["right"] for v in mine if v["kind"] == x), sum(v["kind"] == x for v in mine)) for x in kinds]
            out.append("| %d | %s | %d/%d | %d-%d %% | %s |" % (k, t, right, len(mine), low, high, " | ".join(cells)))
        cut = sum(v["cut"] for key, v in rows.items() if key[0] == "question")
        if cut:
            out += ["", "%d answers were cut off at the length limit; they count as wrong unless the answer was there already." % cut]
        out += ["", "Ranges that overlap a lot mean these questions cannot tell the settings apart."]
    long_rows = sorted((k for k in rows if k[0] == "long"), key=lambda k: (k[3], k[2], k[1]))
    if long_rows:
        out += ["", "## Long texts", "", "| Tokens | Loops | Drafting | Reading (tok/s) | Wait (s) | Writing (tok/s) | Codes found | Combined facts |",
                "|---|---|---|---|---|---|---|---|"]
        for key in long_rows:
            v = rows[key]
            missed = [str(x) + " %" for x, f in zip(DEPTHS, v["found"]) if not f]
            out.append("| %d | %d | %s | %.0f | %.0f | %s | %d/5%s | %d/3 |" % (
                v["prompt_tokens"], key[2], drafts(key[1], key[2]), v["read_tps"], v["wait_s"], v["write_tps"], sum(v["found"]),
                " (missed at %s)" % ", ".join(missed) if missed else "", sum(v["combined"])))
    pairs = [(k, (k[0], "off") + k[2:]) for k in rows if k[0] in ("speed", "long") and k[1] == "on" and k[2] > 1]
    pairs = [(a, b) for a, b in pairs if b in rows]
    if pairs:
        same = sum(rows[a]["answer"] == rows[b]["answer"] for a, b in pairs)
        out += ["", "## Drafting", "", "%d of %d answers are the same, letter for letter, with and without drafting. A different one is not an "
                "error by itself: the two ways round differently, and one near-tie changes everything after it." % (same, len(pairs)), "",
                "| Test | Loops | Reading, with / without | Writing, with / without |", "|---|---|---|---|"]
        for a, b in sorted(pairs, key=lambda p: (p[0][0] == "long", p[0][3:], p[0][2])):
            x, y = rows[a], rows[b]
            out.append("| %s | %d | %s | %s / %s |" % ("short prompt" if a[0] == "speed" else "%d tokens" % x["prompt_tokens"], a[2],
                       "-" if a[0] == "speed" else "%.0f / %.0f" % (x["read_tps"], y["read_tps"]), x["write_tps"], y["write_tps"]))
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    return "\n".join(out)


def self_test():
    """The checks themselves: each must take a right answer and refuse a wrong one."""
    assert is_number(12)("so\n**Answer:** 12 euros.") and not is_number(12)("Answer: 13") and not is_number(12)("it is 12")
    assert is_number(1250)("Answer: 1,250") and is_number(12.5)("Answer: $12.50") and is_number(7)("Answer: 3 + 4 = 7")
    assert is_only("Ben", NAMES)("Answer: Ben") and not is_only("Ben", NAMES)("Answer: Ben or Anna") and is_word("Donau")("Antwort: Die Donau")
    qs = questions()
    assert len(qs) == 6 * PER_KIND and [q[1] for q in qs] == [q[1] for q in questions()]
    for kind, text, check, want in qs:
        assert not check("Answer: I do not know"), text
        assert want is None or check("Answer: " + want), text
        if kind == "reading code":  # the program itself is the judge; it is one of the three above
            code, printed = text.split("```")[1][7:], []
            exec(code, {"print": lambda x: printed.append(x)})
            assert "%g" % printed[0] == want, text
    animals, a_json, sentence, letters = [q[2] for q in qs if q[0] == "instructions"][:4]
    count = int(re.search(r"exactly (\d)", [q[1] for q in qs if q[0] == "instructions"][0]).group(1))
    assert animals("\n".join(["CAT"] * count)) and not animals("\n".join(["CAT"] * (count + 1))) and not animals("\n".join(["Cat"] * count))
    assert is_word("Natrium", "Sodium")("Answer: Sodium")
    text, codes, towns = long_text(4000, 15.5)
    assert all(c in text for c in codes.values()) and [round(100 * text.index(codes[c]) / len(text) / 10) * 10 for c in COLOURS] == list(DEPTHS)
    for chest in CHESTS:
        keeper = re.search(r"%s chest is kept by (\w+)\." % chest, text).group(1)
        assert "%s lives in %s." % (keeper, towns[chest]) in text
    head = "\n".join("- **%s**: %s" % (c.title(), codes[c]) for c in COLOURS)
    good = head + "".join("\n**%s chest:** Name, %s" % (c.title(), towns[c]) for c in CHESTS)
    assert grade_long(good, codes, towns) == ([True] * 5, [True] * 3)
    turned = dict(zip(CHESTS, [towns[c] for c in CHESTS[1:] + CHESTS[:1]]))
    assert grade_long(good, codes, turned)[1] == [False] * 3
    swapped = head.replace(codes["blue"], "x").replace(codes["red"], codes["blue"]).replace("x", codes["red"])
    assert grade_long(swapped, codes, towns) == ([False, True, True, True, False], [False] * 3)
    print("bench-dory: the checks work")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ints = lambda s: [int(x) for x in s.split(",") if x]
    p.add_argument("--contexts", type=ints, default=[16000, 32000, 65000], help="lengths of the long texts, e.g. 16000,32000 (default 16000,32000,65000)")
    p.add_argument("--loops", type=ints, default=[1, 2, 4], help="default 1,2,4")
    p.add_argument("--both-drafts", action="store_true", help="start the server here, with and then without drafting")
    p.add_argument("--no-questions", action="store_true", help="speed and long texts only")
    p.add_argument("--thinking", choices=["off", "medium", "full"], default="off", help="for the questions; medium and full take much longer")
    p.add_argument("--follow-up", action="store_true", help="only check that a second question does not read the conversation again (first of --contexts and --loops; default 16000, 2)")
    p.add_argument("--quick", action="store_true", help="a 4,000-token text and loops 1 and 4 only")
    p.add_argument("--out", help="results folder (default ~/dory-bench/<date and time>)")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--self-test", action="store_true", help="check the checks; needs no server")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if args.quick:
        args.contexts, args.loops = [4000], [1, 4]
    if not args.loops or not all(1 <= k <= 4 for k in args.loops):
        p.error("--loops takes numbers from 1 to 4")
    if any(c < 1000 for c in args.contexts):
        p.error("--contexts takes lengths from 1000")
    if args.follow_up:
        server = Server(args.url)
        if not server.model():
            sys.exit("No server at %s. Start one with scripts/b390-dory2.sh serve." % args.url)
        return follow_up(server, args.contexts[0], args.loops[0] if args.loops != p.get_default("loops") else 2)
    args.out = os.path.expanduser(args.out or "~/dory-bench/" + time.strftime("%Y-%m-%d-%H%M"))
    os.makedirs(args.out, exist_ok=True)

    server, results = Server(args.url), Results(args.out)
    model = server.model()
    if args.both_drafts:
        if model:
            sys.exit("A server is already running at %s. Stop it first (top bar: Stop Server, or Ctrl-C in its terminal): "
                     "--both-drafts starts its own, and two would not fit in memory." % args.url)
        if args.url != p.get_default("url"):
            p.error("--both-drafts starts the server on port 8000; leave --url out")
        passes = [True, False]
    else:
        if not model:
            sys.exit("No server at %s. Start one with scripts/b390-dory2.sh serve, or use --both-drafts." % args.url)
        passes = [model.get("drafter") not in (None, "", "none")]
    quality = not args.no_questions
    without = [k for k in args.loops if k > 1]  # one loop never drafts: nothing to compare
    guess = sum(minutes(args.contexts, args.loops if d or len(passes) == 1 else without, d, quality and (d or len(passes) == 1)) for d in passes)
    print("Results go to %s\nThis takes very roughly %d minutes. Ctrl-C stops it; --out %s carries on later." % (args.out, max(1, round(guess)), args.out), flush=True)

    try:
        for i, drafts in enumerate(passes):
            if args.both_drafts:
                server.start(drafts, args.out)
            model = server.model() or {}
            most, room = model.get("max_loops", 0), model.get("max_model_len", 0)
            if most < max(args.loops):
                sys.exit("This server cannot set %d loops per request (max_loops is %d). Rebuild it, or start it with --dory-loops 4 --slots 1."
                         % (max(args.loops), most))
            fits = [c for c in args.contexts if c + 1000 <= room]
            for c in set(args.contexts) - set(fits):
                print("skipping %d tokens: the server's context is %d" % (c, room))
            args.about = "%s, build %s" % ((model.get("devices") or [{}])[0].get("name", "unknown GPU"), model.get("build", "unknown"))
            if results.get("sentence") is None:
                sample = server.ask(" ".join(filler(random.Random(SEED), 300)), 1, 1, "off")
                results.add(("sentence",), {"tokens": sample["prompt_tokens"] / 300})
            args.per_sentence = results.get("sentence")["tokens"]
            measure(server, results, args, fits, args.loops if i == 0 else without, drafts, quality and i == 0)
            server.stop()
    except KeyboardInterrupt:
        print("\nstopped; carry on with --out " + args.out)
        return 130
    except (RuntimeError, OSError) as error:
        print("\n%s\nWhat is measured so far is kept; carry on with --out %s" % (error, args.out))
        return 1
    finally:
        server.stop()
    print("\n" + report(results, args) + "\n\nSaved in " + os.path.join(args.out, "report.md"))
    return 0


QUESTIONS = questions()

if __name__ == "__main__":
    sys.exit(main())
