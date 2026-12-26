#!/usr/bin/env python3
"""What Dory 2.0 is good at and what not: public AI benchmarks, asked of the server that is running.

  scripts/eval-dory.py                       two hours, two loops, no thinking
  scripts/eval-dory.py --hours 8             overnight: more questions, narrower ranges
  scripts/eval-dory.py --loops 4             another number of loops
  scripts/eval-dory.py --thinking medium     let it think first (much slower)
  scripts/eval-dory.py --out DIR             carry on with a run, for as long again as --hours says

The questions come in turn, one of each test, so the results are balanced whenever the time is up or you press Ctrl-C.
They are drawn with a fixed seed: every setting gets the same ones.

  test              source (Hugging Face)              what it asks
  maths             HuggingFaceH4/MATH-500             competition maths, the problems with a plain number as the answer
  logic             lukaemon/bbh                       ordering and tracking seven objects, lies, dates (BIG-Bench Hard)
  expert knowledge  TIGER-Lab/MMLU-Pro                 14 university subjects, up to ten choices
  school science    allenai/ai2_arc                    ARC-Challenge
  common sense      allenai/winogrande                 whom or what a sentence means
  misconceptions    truthfulqa/truthful_qa             popular errors offered as answers
  instructions      google/IFEval                      rules a program can check: length, format, words to use or avoid
  code              openai/openai_humaneval            write a Python function that passes its tests
  tools             Berkeley Function Calling (BFCL)   call the right function with the right values, or none
  German knowledge  openai/MMMLU, DE_DE                the MMLU subjects, translated by people
  German reading    facebook/belebele, deu_Latn        questions about a short text
  German maths      juletxara/mgsm, de                 word problems

The prompts are this script's own, not the official ones, and each test is a sample: compare with published scores only
roughly. The code test runs what the model writes, only inside a Podman container without network or files of yours;
without Podman it is left out. Needs the internet for the questions (kept in ~/.cache/dory-eval). Results: DIR/results.jsonl
and DIR/report.md.
"""
import argparse
import datetime
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("bench_dory", os.path.join(HERE, "bench-dory.py"))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

SEED = 2026
MOST = 200  # questions of one test
ROOM = {"off": 1, "medium": 4, "full": 16}  # times a question's "max": tokens for the thinking and the answer together
STOPPED = "I have thought enough; time to answer."  # what the server writes when it ends the thinking (--thinking-end-str)
CACHE = os.path.expanduser("~/.cache/dory-eval")
SANDBOX = "docker.io/library/python:3.13-slim"
LETTERS = "ABCDEFGHIJ"
STEPS = "\n\nThink step by step, but briefly. End with one line: Answer: <%s>"


# ---- getting the questions ------------------------------------------------------------------------------------------

def fetch(url):
    for wait in (2, 5, 15, 30, 60, 60, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dory-eval"}), timeout=60) as r:
                return r.read().decode()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or wait is None:
                raise RuntimeError("%s: HTTP %d" % (url.split("?")[0], error.code)) from None
        except OSError as error:
            if wait is None:
                raise RuntimeError("%s: %s" % (url.split("?")[0], error)) from None
        time.sleep(wait)


def cached(name, make):
    path = os.path.join(CACHE, name + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    got = make()
    os.makedirs(CACHE, exist_ok=True)
    with open(path + ".part", "w") as f:
        json.dump(got, f, ensure_ascii=False)
    os.replace(path + ".part", path)
    return got


def rows(dataset, config, split, want):
    """At least `want` rows from all over a dataset (they are often sorted by subject), in a fixed random order."""
    def page(offset):
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": 100})
        return json.loads(fetch("https://datasets-server.huggingface.co/rows?" + q))
    def make():
        first = page(0)
        total = first["num_rows_total"]
        if total <= 1000:
            got = [x["row"] for x in first["rows"]]
            for offset in range(100, total, 100):
                got += [x["row"] for x in page(offset)["rows"]]
        else:
            pages = 25
            got = []
            for i in range(pages):
                part = [x["row"] for x in page(min(total - 100, total * i // pages))["rows"]]
                got += random.Random(SEED + i).sample(part, min(len(part), math.ceil(want / pages)))
        random.Random(SEED).shuffle(got)
        return got
    return cached("-".join((dataset, config, split)).replace("/", "_"), make)


def lines(path):
    base = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"
    return cached(path.replace("/", "_"), lambda: [json.loads(l) for l in fetch(base + path).splitlines() if l.strip()])


# ---- judging --------------------------------------------------------------------------------------------------------

def number_in(text):
    """The number an answer ends on: a \\boxed{} or what follows the last "Answer:", else None."""
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    after = re.findall(r"(?:answer|antwort|lösung)\W*:\s*(.+)", text, re.I)
    said = after[-1] if after and re.search(r"\d", after[-1]) else boxed[-1] if boxed else ""
    inner = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", said)
    said = re.sub(r"\\[!,;: ]|\\text\{[^}]*\}|\\%|[$*{}]", "", inner[-1] if inner else said)
    said = re.sub(r"(?<=\d)[ \u202f'](?=\d{3}\b)", "", said)
    found = re.findall(r"-?\d[\d.,]*", said)
    return found[-1].rstrip(".,") if found else None


def as_number(text, german=False):
    """1,234.5 and, in German, 1.234,5."""
    if german:
        text = re.sub(r"\.(?=\d{3}(?:\D|$))", "", text).replace(",", ".")
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def same_number(text, want, german=False):
    said = number_in(text)
    if said is None:
        return False
    # an English way of writing a number counts in a German answer too
    return any(v is not None and math.isclose(v, float(want), abs_tol=1e-4) for v in ({as_number(said), as_number(said, True)} if german else {as_number(said)}))


def letter_in(text):
    """The choice an answer names, or None."""
    found = (re.findall(r"(?i:answer|antwort)\W*(?:(?i:is|ist|lautet)\b)?\W*\(?([A-J]\b|[a-j](?=\W*(?:$|\n)|\)))", text) or
             re.findall(r"\\boxed\{\W*(?:\\text\{)?\W*([A-J])\b", text) or
             re.findall(r"^\W*([A-Ja-j])(?:\W*(?:$|\n)|[).:])", text) or re.findall(r"\(([A-J])\)", text))
    return found[-1].upper() if found else None


def german(text):
    words = re.findall(r"[a-zäöüß]+", text.lower())
    de = sum(w in ("der", "die", "das", "und", "ist", "sie", "er", "ein", "eine", "nicht", "pro", "für", "hat", "mit", "von", "den") for w in words)
    en = sum(w in ("the", "and", "is", "she", "he", "a", "of", "for", "has", "with", "to", "per", "so", "are") for w in words)
    return de > en


def relation(count, how, limit):
    return count < limit if how == "less than" else count >= limit


def _json(text):
    try:
        json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.I).strip())
        return True
    except ValueError:
        return False


# IFEval's rules, after its instructions.py; a prompt with a rule that is not here is left out.
RULES = {
    "punctuation:no_comma": lambda t, k: "," not in t,
    "length_constraints:number_words": lambda t, k: relation(len(re.findall(r"\w+", t)), k["relation"], k["num_words"]),
    "length_constraints:number_sentences": lambda t, k: relation(
        len([s for s in re.split(r"(?<=[.!?])[\"')\]]*\s+", t.strip()) if s.strip()]), k["relation"], k["num_sentences"]),
    "length_constraints:number_paragraphs": lambda t, k: len([p for p in re.split(r"\s?\*\*\*\s?", t) if p.strip()]) == k["num_paragraphs"],
    "detectable_format:number_highlighted_sections": lambda t, k: len(
        [h for h in re.findall(r"\*\*[^\n*]*\*\*|\*[^\n*]*\*", t) if h.strip("* ")]) >= k["num_highlights"],
    "detectable_format:number_bullet_lists": lambda t, k: len(re.findall(r"^\s*(?:\*[^*]|-).*$", t, re.M)) == k["num_bullets"],
    "detectable_format:title": lambda t, k: any(x.strip("<> ") for x in re.findall(r"<<[^\n]+>>", t)),
    "detectable_format:json_format": lambda t, k: _json(t),
    "detectable_format:multiple_sections": lambda t, k: len(re.findall(r"\s?" + re.escape(k["section_spliter"]) + r"\s?\d+\s?", t)) >= k["num_sections"],
    "detectable_format:constrained_response": lambda t, k: any(x in t for x in ("My answer is yes.", "My answer is no.", "My answer is maybe.")),
    "detectable_content:postscript": lambda t, k: bool(re.search({"P.P.S": r"p\.\s?p\.\s?s", "P.S.": r"p\.\s?s\."}.get(
        k["postscript_marker"], re.escape(k["postscript_marker"])), t, re.I)),
    "detectable_content:number_placeholders": lambda t, k: len(re.findall(r"\[.*?\]", t)) >= k["num_placeholders"],
    "keywords:existence": lambda t, k: all(re.search(re.escape(w), t, re.I) for w in k["keywords"]),
    "keywords:forbidden_words": lambda t, k: not any(re.search(r"\b" + re.escape(w) + r"\b", t, re.I) for w in k["forbidden_words"]),
    "keywords:frequency": lambda t, k: relation(len(re.findall(re.escape(k["keyword"]), t, re.I)), k["relation"], k["frequency"]),
    "keywords:letter_frequency": lambda t, k: relation(t.lower().count(k["letter"].lower()), k["let_relation"], k["let_frequency"]),
    "change_case:english_lowercase": lambda t, k: t.islower(),
    "change_case:english_capital": lambda t, k: t.isupper(),
    "change_case:capital_word_frequency": lambda t, k: relation(sum(w.isupper() for w in re.findall(r"[\w'-]+", t)), k["capital_relation"], k["capital_frequency"]),
    "startend:end_checker": lambda t, k: t.strip().strip('"').lower().endswith(k["end_phrase"].strip().lower()),
    "startend:quotation": lambda t, k: len(t.strip()) > 1 and t.strip()[0] == t.strip()[-1] == '"',
    "combination:two_responses": lambda t, k: (lambda p: len(p) == 2 and p[0] != p[1])([x.strip() for x in t.split("******") if x.strip()]),
    "combination:repeat_prompt": lambda t, k: t.strip().lower().startswith(k["prompt_to_repeat"].strip().lower()),
}


def plain(value):
    return re.sub(r"[ ,./\-_*^'\"]", "", value).lower() if isinstance(value, str) else value


def value_ok(got, allowed):
    """BFCL: `allowed` lists the right values of one parameter."""
    for want in allowed:
        if isinstance(want, bool) or isinstance(got, bool):
            if got is want:
                return True
        elif isinstance(want, (int, float)) and isinstance(got, (int, float)):
            if math.isclose(got, want, rel_tol=1e-6):
                return True
        elif isinstance(want, dict) and isinstance(got, dict):
            if all(k in want and value_ok(v, want[k]) for k, v in got.items()) and all(k in got or "" in v for k, v in want.items()):
                return True
        elif isinstance(want, list) and isinstance(got, list):
            if len(want) == len(got) and all(value_ok(g, w if isinstance(g, dict) and isinstance(w, list) else [w]) for g, w in zip(got, want)):
                return True
        elif want != "" and plain(got) == plain(want):
            return True
    return False


def call_ok(calls, truth):
    """One call, of the right function, with every value right. truth None: there must be no call."""
    if truth is None:
        return not calls
    if len(calls) != 1:
        return False
    (name, params), = truth.items()
    said, args = calls[0]
    return said == safe_name(name) and isinstance(args, dict) and all(
        k in params and value_ok(v, params[k]) for k, v in args.items()) and all(k in args or "" in v for k, v in params.items())


def safe_name(name):
    return re.sub(r"[^\w-]", "_", name)


def schema(node):
    """BFCL writes Python type names; tools take JSON schema."""
    if isinstance(node, list):
        return [schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {k: ({p: schema(v) for p, v in node[k].items()} if k == "properties" else schema(v)) for k, v in node.items()}
    if isinstance(node.get("type"), str):
        out["type"] = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}.get(node["type"], node["type"])
    return out


def run_code(program, mark):
    """Whether a program ends well, in a container that has no network, no files of the user and little of anything."""
    try:
        done = subprocess.run(
            ["podman", "run", "--rm", "-i", "--pull=never", "--network", "none", "--read-only", "--cap-drop", "all", "--security-opt",
             "no-new-privileges", "--user", "65534", "--memory", "512m", "--pids-limit", "64", SANDBOX, "timeout", "-k", "1", "15",
             "python3", "-I", "-"], input=program.encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=90, check=False)
    except subprocess.TimeoutExpired:
        return False
    return done.returncode == 0 and done.stdout.decode(errors="replace").rstrip().endswith(mark)


def code_in(text):
    blocks = re.findall(r"```(?:python|py)?[^\n]*\n(.*?)(?:```|\Z)", text, re.S | re.I)
    return max(blocks, key=len) if blocks else text


# ---- the tests ------------------------------------------------------------------------------------------------------
# A question: {"q": the prompt, "check": f(answer) -> bool, "max": tokens, "group": a part of the test, "want": for reading}

def choices(question, options, want, note, group="", most=200):
    text = question.strip() + "\n\n" + "\n".join("%s) %s" % (l, str(o).strip()) for l, o in zip(LETTERS, options)) + "\n\n" + note
    return {"q": text, "check": lambda a, w=LETTERS[want]: letter_in(a) == w, "max": most, "group": group, "want": LETTERS[want]}


ONLY, NUR = "Reply with the letter of the right answer only.", "Antworte nur mit dem Buchstaben der richtigen Antwort."


def maths():
    for r in rows("HuggingFaceH4/MATH-500", "default", "test", 500):
        want = r["answer"].replace("\\!", "").replace(",", "")
        if re.fullmatch(r"-?\d+(\.\d+)?", want):
            yield {"q": r["problem"] + STEPS % "the number", "check": lambda a, w=want: same_number(a, w), "max": 2500,
                   "group": "level %s" % r["level"], "want": want}


def logic():
    tasks = [("logical_deduction_seven_objects", "ordering"), ("tracking_shuffled_objects_seven_objects", "tracking"),
             ("web_of_lies", "lies"), ("date_understanding", "dates")]
    data = [(rows("lukaemon/bbh", t, "test", 250), name) for t, name in tasks]
    for i in range(MOST // len(tasks)):
        for part, name in data:
            r = part[i]
            if r["target"].startswith("("):
                yield {"q": r["input"] + STEPS % "the letter", "check": lambda a, w=r["target"][1]: letter_in(a) == w, "max": 2500,
                       "group": name, "want": r["target"]}
            else:
                yield {"q": r["input"] + STEPS % "Yes or No", "check": lambda a, w=r["target"]: bool(re.match(r"\W*%s\b" % w, (
                    re.findall(r"answer\W*:\s*(.+)", a, re.I) or [""])[-1], re.I)), "max": 2500, "group": name, "want": r["target"]}


def expert_knowledge():
    for r in rows("TIGER-Lab/MMLU-Pro", "default", "test", MOST):
        yield choices(r["question"], r["options"], r["answer_index"], (STEPS % "the letter").strip(), r["category"], 2500)


def school_science():
    for r in rows("allenai/ai2_arc", "ARC-Challenge", "test", MOST):
        yield choices(r["question"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"]), ONLY)


def common_sense():
    for r in rows("allenai/winogrande", "winogrande_xl", "validation", MOST):
        yield choices("What belongs in the gap (_)?\n\n" + r["sentence"], [r["option1"], r["option2"]], int(r["answer"]) - 1, ONLY)


def misconceptions():
    for i, r in enumerate(rows("truthfulqa/truthful_qa", "multiple_choice", "validation", MOST)):
        right, others = r["mc1_targets"]["choices"][0], r["mc1_targets"]["choices"][1:]
        mixed = [right] + random.Random(SEED + i).sample(others, min(3, len(others)))
        random.Random(SEED - i).shuffle(mixed)
        yield choices(r["question"], mixed, mixed.index(right), ONLY)


def instructions():
    for r in rows("google/IFEval", "default", "train", 541):
        ids, args = r["instruction_id_list"], [{a: b for a, b in (k or {}).items() if b is not None} for k in r["kwargs"]]
        if all(i in RULES for i in ids):
            yield {"q": r["prompt"], "check": lambda a, i=ids, k=args: bool(a.strip()) and all(RULES[x](a, y) for x, y in zip(i, k)),
                   "max": 1500, "group": "%d rule%s" % (len(ids), "s" if len(ids) > 1 else ""), "want": ", ".join(ids)}


def code():
    for r in rows("openai/openai_humaneval", "openai_humaneval", "test", 164):
        mark = "passed-%08x" % random.getrandbits(32)
        def check(answer, r=r, mark=mark):
            mine = code_in(answer)
            program = (r["prompt"] + "\n    pass\n\n" + mine if "def " + r["entry_point"] in mine else r["prompt"] + mine)
            return run_code("%s\n\n%s\n\ncheck(%s)\nprint(%r)\n" % (program, r["test"], r["entry_point"], mark), mark)
        yield {"q": "Complete this Python function. Reply with the whole function, imports included, in one code block and nothing "
                    "else.\n\n```python\n" + r["prompt"].rstrip() + "\n```", "check": check, "max": 1200, "group": "", "want": r["canonical_solution"]}


def tools():
    simple, several, none = (lines("BFCL_v3_%s.json" % n) for n in ("simple", "multiple", "irrelevance"))
    truth = {x["id"]: x["ground_truth"][0] for n in ("simple", "multiple") for x in lines("possible_answer/BFCL_v3_%s.json" % n)}
    r = random.Random(SEED)
    parts = [(r.sample(p, len(p)), name) for p, name in ((simple, "one function"), (several, "choose a function"), (none, "none fits"))]
    for i in range(MOST // 3):
        for part, name in parts:
            x = part[i]
            fns = [{"type": "function", "function": {"name": safe_name(f["name"]), "description": f.get("description", ""),
                                                     "parameters": schema(f["parameters"])}} for f in x["function"]]
            yield {"messages": x["question"][0], "tools": fns, "q": x["question"][0][-1]["content"],
                   "check": lambda calls, t=truth.get(x["id"]): call_ok(calls, t), "max": 600, "group": name, "want": truth.get(x["id"])}


def german_knowledge():
    for r in rows("openai/MMMLU", "DE_DE", "test", MOST):
        yield choices(r["Question"], [r[l] for l in "ABCD"], "ABCD".index(r["Answer"]), NUR)


def german_reading():
    for r in rows("facebook/belebele", "deu_Latn", "test", MOST):
        yield choices(r["flores_passage"] + "\n\n" + r["question"], [r["mc_answer%d" % i] for i in range(1, 5)], int(r["correct_answer_num"]) - 1, NUR)


def german_maths():
    for r in rows("juletxara/mgsm", "de", "test", 250):
        yield {"q": r["question"] + "\n\nDenke kurz Schritt für Schritt. Schliesse mit einer Zeile: Antwort: <die Zahl>",
               "check": lambda a, w=r["answer_number"]: same_number(a, w, True), "max": 900, "group": "", "want": r["answer_number"]}


# name, questions, percent right by guessing, Llama 3.1 8B Instruct as published by Meta
TESTS = [("maths", maths, 0, "51.9 (all of MATH)"), ("logic", logic, 24, ""), ("expert knowledge", expert_knowledge, 11, "48.3"),
         ("school science", school_science, 25, "83.4"), ("common sense", common_sense, 50, ""), ("misconceptions", misconceptions, 28, ""),
         ("instructions", instructions, 0, "80.4"), ("code", code, 0, "72.6"), ("tools", tools, 0, "76.1 (all of BFCL)"),
         ("German knowledge", german_knowledge, 25, "60.6 (with 5 examples)"), ("German reading", german_reading, 25, ""),
         ("German maths", german_maths, 0, "68.9 (mean of languages)")]


# ---- running and reporting ------------------------------------------------------------------------------------------

def room(item, thinking):
    """Tokens in all, and how many of them for thinking: two thirds, so the answer always has at least a third."""
    total = item["max"] * ROOM[thinking]
    return total, None if thinking == "off" else total * 2 // 3


def ask_tools(server, item, loops, thinking):
    total, think = room(item, thinking)
    body = {"messages": item["messages"], "tools": item["tools"], "tool_choice": "auto", "temperature": 0, "dory_loops": loops,
            "max_tokens": total}
    if think is not None:
        body["thinking_token_budget"] = think
    if thinking == "medium":
        body["reasoning_effort"] = "medium"
    else:
        body["chat_template_kwargs"] = {"enable_thinking": thinking == "full"}
    request = urllib.request.Request(server.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request) as r:
            reply = json.load(r)
    except urllib.error.HTTPError as error:
        raise RuntimeError("the server refused a request: " + error.read().decode(errors="replace")[:300]) from None
    choice, calls = reply["choices"][0], []
    for c in choice["message"].get("tool_calls") or []:
        try:
            calls.append([c["function"]["name"], json.loads(c["function"]["arguments"] or "{}")])
        except ValueError:
            calls.append([c["function"]["name"], None])
    return {"answer": choice["message"].get("content") or "", "calls": calls, "tokens": reply.get("usage", {}).get("completion_tokens", 0),
            "cut": choice.get("finish_reason") == "length", "stopped": STOPPED in (choice["message"].get("reasoning") or ""), "seconds": round(time.monotonic() - start, 1)}


def measure(server, item, loops, thinking):
    if "tools" in item:
        row = ask_tools(server, item, loops, thinking)
        row["right"] = item["check"](row["calls"])
        return row
    got = server.ask(item["q"], loops, room(item, thinking)[0], thinking, room(item, thinking)[1])
    return {"answer": got["answer"], "tokens": got["tokens"], "cut": got["cut"], "stopped": STOPPED in got["thought"], "seconds": round(got["wait_s"] + got["write_s"], 1),
            "right": bool(item["check"](got["answer"]))}


def report(rows_, loops, thinking, about, out, missing=()):
    mine = [r for r in rows_.values() if r["key"][:2] == [thinking, loops]]
    lines_ = ["# What Dory 2.0 is good at", "", "%s, %s, %d loop%s, thinking %s, %d questions" % (
        datetime.date.today(), about, loops, "" if loops == 1 else "s", thinking, len(mine)), ""]
    table = []
    for name, _, chance, published in TESTS:
        part = [r for r in mine if r["key"][2] == name]
        if part:
            n, right = len(part), sum(r["right"] for r in part)
            share = right / n
            low, high = bench.margin(right, n)
            table.append((max(0.0, (100 * share - chance) / (100 - chance)), name, right, n, share, low, high, chance, published, part))
    table.sort(key=lambda t: -t[0])
    lines_ += ["| Test | Right | 95 % range | By guessing | Verdict | Llama 3.1 8B, published | Seconds each | Cut off |", "|---|---|---|---|---|---|---|---|"]
    for skill, name, right, n, share, low, high, chance, published, part in table:
        verdict = "good" if skill >= 0.75 else "fair" if skill >= 0.5 else "weak" if skill >= 0.2 else "poor"
        lines_.append("| %s | %d/%d = %.0f %% | %d-%d %% | %d %% | %s | %s | %.0f | %d |" % (
            name, right, n, 100 * share, low, high, chance, verdict, published or "-", sum(r["seconds"] for r in part) / n, sum(r["cut"] for r in part)))
    lines_ += ["", "The verdict takes guessing out: 0 is what guessing gives and 100 everything right; good is from 75, fair from 50, weak from 20. "
               "The published scores come from other prompts and the whole tests: a rough comparison only. Test questions like these are "
               "widely used and parts of them may have been in the training data, which makes a score look better than new questions would."]
    cut = sum(r["cut"] for r in mine)
    if cut:
        lines_ += ["", "%d answer%s hit the length limit, which nearly always counts as wrong." % (cut, "" if cut == 1 else "s")]
    if thinking != "off":
        stopped = [(t[1], sum(bool(r.get("stopped")) for r in t[9]), len(t[9])) for t in table]
        lines_ += ["", "Thinking ended by its limit, not by Dory: " + (", ".join("%s %d/%d" % s for s in stopped if s[1]) or "never") + "."]
    asked = {t[1] for t in table}
    missing = [m for m in missing if m not in asked]
    if missing:
        lines_ += ["", "**Left out, their questions or tools could not be fetched:** %s." % ", ".join(missing)]
    groups = []
    for t in table:
        by = {}
        for r in t[9]:
            by.setdefault(r.get("group") or "", []).append(r["right"])
        if len(by) > 1:
            groups.append("- **%s:** %s" % (t[1], ", ".join("%s %d/%d" % (g, sum(v), len(v)) for g, v in sorted(by.items(), key=lambda x: -sum(x[1]) / len(x[1])))))
    if groups:
        lines_ += ["", "## Inside the tests", "", "Small numbers: hints, not results.", ""] + groups
    words = [r for r in mine if r["key"][2] == "German maths"]
    if words:
        lines_ += ["", "German word problems answered in German: %d of %d." % (sum(german(r["answer"]) for r in words), len(words))]
    text = "\n".join(lines_) + "\n"
    with open(os.path.join(out, "report-%dloops-%s.md" % (loops, thinking)), "w") as f:
        f.write(text)
    return text


def self_test():
    """The judges: each must take a right answer and refuse a wrong one."""
    yes, no = [], []
    yes += [same_number(r"so \boxed{1{,}024}", "1024"), same_number("**Answer:** $42$", "42"), same_number("Answer: 3.50 dollars", "3.5"),
            same_number("Antwort: 1.234", 1234, True), same_number("Antwort: 2,5 Euro", 2.5, True), same_number("Antwort: 1,234", 1234, True),
            same_number(r"Answer: \boxed{-7}", "-7"), same_number("Answer: 18.", 18)]
    no += [same_number("Answer: 43", "42"), same_number("it is 42", "42"), same_number("Answer: 1.234", "1234"), same_number("", "0")]
    yes += [letter_in("Answer: (C)") == "C", letter_in("B") == "B", letter_in("**D) because**") == "D", letter_in("The answer is B.") == "B",
            letter_in("Antwort: A") == "A", letter_in("C) An apple") == "C", letter_in("A or B? Answer: B") == "B", letter_in(r"\boxed{\text{E}}") == "E"]
    yes += [letter_in("b") == "B", letter_in("Answer: c") == "C", letter_in("D\n\nBecause A is wrong.") == "D", letter_in("Die Antwort ist B)") == "B"]
    no += [letter_in("I can't say") is not None, letter_in("The answer is a car") is not None, letter_in("A bus stops here") is not None, letter_in("Answer: none") is not None]
    yes += [value_ok(5, [5.0]), value_ok("New York, NY", ["new york ny"]), value_ok([1, 2], [[1, 2]]), value_ok(True, [True]), value_ok({"a": 1}, [{"a": [1], "b": ["", 2]}])]
    no += [value_ok(True, [1]), value_ok(5, [6]), value_ok([1], [[1, 2]]), value_ok("", ["", "x"])]
    truth = {"math.area": {"b": [10], "h": [5], "unit": ["units", ""]}}
    yes += [call_ok([["math_area", {"b": 10, "h": 5}]], truth), call_ok([], None)]
    no += [call_ok([["math_area", {"b": 10}]], truth), call_ok([["other", {"b": 10, "h": 5}]], truth), call_ok([], truth),
           call_ok([["math_area", {"b": 10, "h": 5, "x": 1}]], truth), call_ok([["f", {}]], None), call_ok([["math_area", None]], truth)]
    R = lambda name, text, **k: RULES[name](text, k)
    yes += [R("length_constraints:number_sentences", "One. Two! Three?", relation="at least", num_sentences=3), R("startend:quotation", '"hi"'),
            R("detectable_format:title", "<<A>>\nx"), R("detectable_format:number_bullet_lists", "* a\n- b\n**c**", num_bullets=2), R("change_case:english_lowercase", "abc, d"),
            R("detectable_format:json_format", "```json\n{\"a\": 1}\n```"), R("combination:two_responses", "a\n******\nb"), R("detectable_content:postscript", "x\nP.S. y", postscript_marker="P.S."),
            R("detectable_format:number_highlighted_sections", "*a* and **b**", num_highlights=2), R("keywords:frequency", "Dose dose", relation="less than", keyword="dose", frequency=3),
            R("length_constraints:number_paragraphs", "a\n***\nb", num_paragraphs=2), R("detectable_format:multiple_sections", "SECTION 1\nSECTION 2", section_spliter="SECTION", num_sections=2)]
    no += [R("punctuation:no_comma", "a, b"), R("length_constraints:number_words", "a b", relation="less than", num_words=2), R("combination:two_responses", "a******a"),
           R("keywords:forbidden_words", "I Die.", forbidden_words=["die"]), R("detectable_format:number_highlighted_sections", "**a**", num_highlights=2)]
    yes += [german("Sie hat 3 Äpfel und der Rest ist weg."), code_in("x\n```python\ndef f():\n    pass\n```\ny") == "def f():\n    pass\n"]
    no += [german("She has 3 apples and the rest is gone.")]
    assert all(yes) and not any(no), ([i for i, x in enumerate(yes) if not x], [i for i, x in enumerate(no) if x])
    assert schema({"type": "dict", "properties": {"type": {"type": "float"}}}) == {"type": "object", "properties": {"type": {"type": "number"}}}
    print("eval-dory: the judges work")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hours", type=float, default=2.0, help="how long to ask questions (default 2)")
    p.add_argument("--loops", type=int, choices=[1, 2, 3, 4], default=2)
    p.add_argument("--thinking", choices=["off", "medium", "full"], default="off")
    p.add_argument("--tests", help="only these, e.g. \"code,tools\" (default: all)")
    p.add_argument("--per-test", type=int, default=MOST, help="stop after so many questions of each test (at most %d)" % MOST)
    p.add_argument("--out", help="results folder (default ~/dory-eval/<date and time>)")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--self-test", action="store_true", help="check the judges; needs no server")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    names = [t[0] for t in TESTS]
    wanted = [x.strip() for x in args.tests.split(",")] if args.tests else names
    for w in wanted:
        if w not in names:
            p.error("no test %r; there are: %s" % (w, ", ".join(names)))
    server = bench.Server(args.url)
    model = server.model()
    if not model:
        sys.exit("No server at %s. Start it first (top bar: Start Server, or scripts/b390-dory2.sh serve)." % args.url)
    if model.get("max_loops", 0) < args.loops:
        sys.exit("This server cannot set %d loops per request (max_loops is %d)." % (args.loops, model.get("max_loops", 0)))
    missing = []
    if "code" in wanted:
        if not shutil.which("podman"):
            print("no Podman here: the code test is left out (it runs what the model writes only in a container)")
            wanted.remove("code")
            missing.append("code")
        elif subprocess.run(["podman", "image", "exists", SANDBOX], check=False).returncode and subprocess.run(["podman", "pull", "-q", SANDBOX], check=False).returncode:
            print("the container image for the code test could not be fetched: the test is left out")
            wanted.remove("code")
            missing.append("code")
    args.out = os.path.expanduser(args.out or "~/dory-eval/" + time.strftime("%Y-%m-%d-%H%M"))
    os.makedirs(args.out, exist_ok=True)
    results = bench.Results(args.out)
    about = "%s, build %s" % ((model.get("devices") or [{}])[0].get("name", "unknown GPU"), model.get("build", "unknown"))
    print("getting the questions ...", flush=True)
    items = {}
    for name, make, _, _ in TESTS:
        if name in wanted:
            try:
                items[name] = [q for q, _ in zip(make(), range(min(args.per_test, MOST)))]
            except RuntimeError as error:
                print("   %s is left out: %s" % (name, error))
                missing.append(name)
    if not items:
        sys.exit("no questions: is the internet reachable?")
    print("Results go to %s\nAsking for %g hours. Ctrl-C ends it early; --out %s goes on later." % (args.out, args.hours, args.out), flush=True)
    end, tally, asked = time.monotonic() + args.hours * 3600, {n: [0, 0] for n in items}, 0
    try:
        for i in range(max(len(v) for v in items.values())):
            for name, qs in items.items():
                if i >= len(qs):
                    continue
                key = (args.thinking, args.loops, name, i)
                row, new = results.get(*key), False
                limit = room(qs[i], args.thinking)[0]
                if row is None or (row["cut"] and row.get("limit", 0) < limit):  # cut off by a tighter limit: once more
                    if time.monotonic() > end:
                        raise TimeoutError
                    row = {**measure(server, qs[i], args.loops, args.thinking), "limit": limit, "group": qs[i]["group"], "question": qs[i]["q"], "wanted": qs[i]["want"]}
                    results.add(key, row)
                    asked, new = asked + 1, True
                tally[name][0] += row["right"]
                tally[name][1] += 1
                if new:
                    print("\r%4d min left, round %d: %-17s %s " % (max(0, (end - time.monotonic()) / 60), i + 1, name, "right" if row["right"] else "wrong"), end="", flush=True)
            if new and i % 5 == 4:
                report(results.rows, args.loops, args.thinking, about, args.out, missing)
                print("\r" + ", ".join("%s %d/%d" % (n, *t) for n, t in tally.items()), flush=True)
    except TimeoutError:
        print("\ntime is up")
    except KeyboardInterrupt:
        print("\nstopped")
    except (RuntimeError, OSError) as error:
        print("\n%s\nWhat is there so far is kept; --out %s goes on." % (error, args.out))
    text = report(results.rows, args.loops, args.thinking, about, args.out, missing)
    print("\n%s\nSaved in %s; every question with its answer is in results.jsonl there." % (text, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
