#!/usr/bin/env python3
"""Собрать точный вход decision-моделей из публичного репозитория."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
import hotpotqa as hp  # noqa: E402

RAW = REPO / "pipeline/data/hotpotqa_raw"
OUT = REPO / "work/decision_inputs"
DATA_FILE = "validation-00000-of-00001.parquet"
DATA_SHA = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
MAIN_SHA = "b0c129dfbc42983189b1f9bf8112142bc32fc2f9757e1914ef2e5a41fd639af5"
KAGGLE = [
    "gemma12b", "gemma26b", "gptoss20b", "lfm12b", "lfm12bthinking",
    "lfm26b", "nemotron4b", "qwen9b", "yandex8b",
]
SERIES = ["gemmae2b", "gemmae4b", "qwen2b", "qwen4b"]
RUNS = {
    "qwen08": "main_qwen08_q4_hotpotqa_v2",
    "qwen2b": "main_qwen2b_hotpotqa_series_v1",
    "qwen4b": "main_qwen4b_hotpotqa_series_v1",
    "gemmae2b": "main_gemmae2b_hotpotqa_series_v1",
    "gemmae4b": "main_gemmae4b_hotpotqa_series_v1",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def wire_state(prompt, candidate):
    suffix = "\n" + hp.INSTRUCTION
    assert prompt.startswith(hp.PROMPT_PREFIX) and prompt.endswith(suffix)
    paragraphs, sep, question = prompt[len(hp.PROMPT_PREFIX):-len(suffix)].rpartition(
        "\n\nQuestion: "
    )
    assert sep and paragraphs.startswith("[1] ") and question.strip() and candidate.strip()
    return {
        "request": question,
        "paragraphs": paragraphs,
        "candidate_response": candidate,
        "response_requirement": (
            "Use the supplied paragraphs to answer the question. " + hp.INSTRUCTION
        ),
    }


def load_answers(gen):
    """Протокол и ответы генератора: id -> (answer, hotpot_em)."""
    if gen in KAGGLE:
        base = REPO / f"pipeline/out/jev_hotpot_kaggle_v1/{gen}"
        proto = json.loads((base / "protocol.json").read_text(encoding="utf-8"))
        cands = json.loads((base / "candidate_answers.json").read_text(encoding="utf-8"))
        return proto, {c["id"]: (c["answer"], int(c["em"])) for c in cands}

    if gen in SERIES:
        proto = json.loads(
            (REPO / f"pipeline/out/jev_hotpot_series_v1/{gen}/protocol.json")
            .read_text(encoding="utf-8")
        )
    else:  # qwen08: канонический список, Jev для него не считался
        proto = json.loads(
            (REPO / "pipeline/out/jev_hotpot_kaggle_v1/gemma12b/protocol.json")
            .read_text(encoding="utf-8")
        )
    run = REPO / "pipeline/out" / RUNS[gen]
    meta = {
        m["id"]: m["answer"]
        for m in (
            json.loads(line)
            for line in (run / "meta.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    labels = {
        r["id"]: int(r["hotpot_em"])
        for r in csv.DictReader((run / "labels.csv").open(encoding="utf-8"))
    }
    return proto, {i: (a, labels[i]) for i, a in meta.items() if i in labels}


def main():
    parquet = RAW / DATA_FILE
    assert sha256(parquet) == DATA_SHA, "wrong pinned parquet"
    table = pq.read_table(parquet, columns=["id", "question", "context", "answer"])
    selected = hp.select_samples(table.to_pylist())
    inputs, _ = hp.make_inputs(selected["main"])

    check = OUT / "_main_check.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(check, inputs)
    assert sha256(check) == MAIN_SHA, "main.jsonl reconstruction mismatch"
    check.unlink()

    for gen in KAGGLE + SERIES + ["qwen08"]:
        proto, answers = load_answers(gen)
        questions = proto["questions"]
        rows = []
        for test in proto["test"]:
            gid, row = test["id"], test["row"]
            assert gid in answers, (gen, gid)
            answer, em = answers[gid]
            state = wire_state(inputs[row]["question"], answer)
            body = json.dumps(
                {"model": "jev-1.13-free", "state": state, "questions": questions},
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
            digest = hashlib.sha256(body).hexdigest()
            expect = None if gen == "qwen08" else test.get("request_sha256")
            if expect is not None:
                assert digest == expect, (gen, gid)
            rows.append(
                {
                    "id": gid,
                    "row": row,
                    "hotpot_em": em,
                    "request_sha256": digest,
                    "state": state,
                    "questions": questions,
                }
            )
        out = OUT / f"decision_inputs.{gen}.jsonl"
        write_jsonl(out, rows)
        print(f"{gen}: {len(rows)} -> {out}")


if __name__ == "__main__":
    main()
