#!/usr/bin/env python3
"""Optional extras (not graded): door 2 needle, KV q8_0 slots, extra slot/prefix/burst sweeps, $/1M token.

  python tools/optional.py slots --model models/Qwen3-8B-Q4_K_M.gguf --np 8 16 --cache-types f16 q8_0
  python tools/optional.py needle --models models/Qwen3-8B-Q4_K_M.gguf models/Qwen3-8B-Q8_0.gguf --targets 16384 32768
  python tools/optional.py sweep --np 8 --rates 0.1 0.15 0.2 0.25 --tag np8
  python tools/optional.py sweep --np 4 8 --rates 0.1 0.15 0.2 0.25 --kv q8_0 --tag np4-8-kvq8
  python tools/optional.py sweep --np 1 --rates 0.02 0.04 --n 6 --prefix unique --timeout 180 --tag prefix-unique
  python tools/optional.py sweep --np 2 --rates 0.1 0.15 0.2 --burstiness 0.5 --tag burst05
  python tools/optional.py price --price-per-hour 0.10 0.30 0.60

Every subcommand writes results/optional/<tag>.json and never touches the graded results/*.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps"))

from _common import find_model, machine, table  # noqa: E402

from servekit import kv  # noqa: E402
from servekit.client import complete  # noqa: E402
from servekit.load import knee, run_open_loop, summarize  # noqa: E402
from servekit.prompts import DATA, NO_THINK, load_prompt  # noqa: E402
from servekit.server import llama_server, version  # noqa: E402

OUT = ROOT / "results" / "optional"
NEEDLE = "Ghi chú của điều phối viên ca tối: mã đơn hàng cần đối chiếu là LX-7731, giao tại kho Đà Nẵng."


def stamp(**extra) -> dict:
    return {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "engine": version(), "machine": machine(), **extra}


def save(name: str, data: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    text = json.dumps(data, ensure_ascii=False, indent=1)
    text = text.replace(json.dumps(str(ROOT))[1:-1] + "/", "")
    p.write_text(text, encoding="utf-8")
    print(f"→ {p.relative_to(ROOT)}")
    return p


def kv_extra(cache_type: str) -> list[str]:
    return [] if cache_type == "f16" else ["-ctk", cache_type, "-ctv", cache_type, "-fa", "on"]


# ---------------------------------------------------------------- door 2: needle in a haystack

def tokenize(url: str, text: str, chunk_chars: int = 6000) -> int:
    """Token count via llama-server /tokenize, in paragraph-sized chunks.

    /tokenize truncates at the server's n_ctx (the probe server runs at 4096), so a 30k-token document has to be
    counted piece by piece. Chunk boundaries add a token or two; the calibration loop below absorbs that.
    """
    import urllib.request
    pieces, cur = [], ""
    for para in text.split("\n\n"):
        if cur and len(cur) + len(para) + 2 > chunk_chars:
            pieces.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        pieces.append(cur)
    total = 0
    for p in pieces:
        req = urllib.request.Request(f"{url}/tokenize", data=json.dumps({"content": p}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            total += len(json.loads(r.read())["tokens"])
    return total


def haystack(url: str, target_tokens: int, depth: float = 0.6) -> str:
    """Repeat the LogiX text until ~target_tokens, measured with the real tokenizer, needle hidden at depth."""
    raw = (DATA / "kld_text.txt").read_text(encoding="utf-8")
    units = []  # fixed ~1200-char pieces: the source has one 23k-char paragraph that would wreck any unit-based count
    while raw.strip():
        cut = raw.rfind(" ", 0, 1200)
        cut = cut if cut > 400 else min(len(raw), 1200)
        units.append(raw[:cut].strip())
        raw = raw[cut:]

    def build(n_chars: int) -> str:
        out, chars = [], 0
        while chars < n_chars:
            u = units[len(out) % len(units)]
            out.append(u)
            chars += len(u) + 2
        out.insert(int(len(out) * depth), NEEDLE)
        return "\n\n".join(out)

    text = build(target_tokens * 3)
    for _ in range(4):  # chars/token of Vietnamese is nowhere near 3; calibrate on the real tokenizer
        n = tokenize(url, text)
        if abs(n - target_tokens) <= target_tokens * 0.02:
            break
        text = build(int(len(text) * target_tokens / n))
    return text


def needle_prompt(url: str, target_tokens: int) -> str:
    return (f"<|im_start|>system\nBạn là trợ lý đọc tài liệu vận hành. Trả lời ngắn, chỉ nêu thông tin được hỏi.<|im_end|>\n"
            f"<|im_start|>user\n{haystack(url, target_tokens)}\n\n"
            f"Câu hỏi: Mã đơn hàng trong ghi chú của điều phối viên ca tối là gì? Chỉ trả lời mã.<|im_end|>\n"
            f"<|im_start|>assistant\n{NO_THINK}")


def cmd_needle(a: argparse.Namespace) -> None:
    # A 4k-context server only for /tokenize: the prompt must be built with the real tokenizer,
    # because chars/token for Vietnamese is nowhere near the 3-4 a guess would use.
    with llama_server(a.models[0], a.port, 4096, 1, log=ROOT / "results" / "logs" / "needle-tokenize.log") as (url, _):
        prompts = {(Path(m).name, t): needle_prompt(url, t) for m in a.models for t in a.targets}
        ntok = {k: tokenize(url, p) for k, p in prompts.items()}
    rows = []
    for model in a.models:
        for target in a.targets:
            key = (Path(model).name, target)
            prompt, n = prompts[key], ntok[key]
            ctx = n + 512
            log = ROOT / "results" / "logs" / f"needle-{Path(model).stem}-{target}.log"
            rec = {"model": key[0], "target_tokens": target, "prompt_tokens": n, "ctx": ctx}
            print(f"… needle {key[0]} @ {target} token (prompt {n} token)")
            try:
                with llama_server(model, a.port, ctx, 1, log=log, wait_s=300) as (url, argv):
                    r = asyncio.run(complete(url, {"prompt": prompt, "n_predict": 16, "temperature": 0,
                                                   "cache_prompt": False}, 3600))
                    rec.update(argv=[Path(argv[0]).name] + argv[1:], ok=r.ok, error=r.error,
                               prompt_n=r.timings.get("prompt_n"), ttft_s=r.ttft,
                               answer=r.text.strip().splitlines()[0][:80] if r.text.strip() else "",
                               found=bool(re.search(r"LX[-\s]?7731", r.text, re.I)))
            except SystemExit as e:  # server refused to start (out of memory) or died mid-request
                rec.update(ok=False, error=str(e)[-300:])
            rows.append(rec)
    print(table([[x["model"], x["target_tokens"], x.get("prompt_n"), x.get("ttft_s") and round(x["ttft_s"], 1),
                  "OK" if x.get("found") else "MISS", (x.get("error") or x.get("answer") or "")[:40]] for x in rows],
                ["model", "target", "prompt_n", "TTFT s", "needle", "answer/error"]))
    save("needle.json", stamp(rows=rows))


# ---------------------------------------------------------------- how many slots fit (KV f16 vs q8_0)

def cmd_slots(a: argparse.Namespace) -> None:
    model = find_model(a.model, "*Q4_K_M*.gguf")
    cfg = kv.load_config(ROOT / "data" / "configs" / "Qwen3-8B.json")
    rows = []
    for ct in a.cache_types:
        for np_ in a.np:
            ctx = 4096 * np_
            log = ROOT / "results" / "logs" / f"slots-{Path(model).stem}-{ct}-np{np_}.log"
            rec = {"model": Path(model).name, "cache_type": ct, "np": np_, "ctx": ctx,
                   "calc_mib": round(kv.kv_mib(cfg, ctx, ct), 1)}
            print(f"… slots {ct} -np {np_} (-c {ctx})")
            try:
                with llama_server(model, a.port, ctx, np_, kv_extra(ct), log=log, verbose=True, wait_s=300) as (_, argv):
                    rec["argv"] = [Path(argv[0]).name] + argv[1:]
                rep = kv.parse_server_log(log.read_text(encoding="utf-8", errors="replace"))
                rec.update(ok=True, server_mib=rep.get("total_mib"), cells=rep.get("cells"))
            except SystemExit as e:
                rec.update(ok=False, error=str(e)[-300:])
            rows.append(rec)
    print(table([[x["cache_type"], x["np"], x["ctx"], x["calc_mib"], x.get("server_mib"), "OK" if x["ok"] else "FAIL"]
                 for x in rows], ["kv", "-np", "-c", "calc MiB", "server MiB", "start"]))
    save("slots.json", stamp(model=Path(model).name, rows=rows))


# ---------------------------------------------------------------- extra sweeps

def payload_fn(prefix: str, n_predict: int):
    # one counter for the whole run: with --prefix unique every request must differ, including across load
    # levels, otherwise the second level reads the first level's KV cache and stops measuring a cold prefix.
    counter = {"n": 0}

    def make(i: int) -> dict:
        p = load_prompt(i)
        if prefix == "unique":
            counter["n"] += 1
            p = p.replace("<|im_start|>system\n", f"<|im_start|>system\nPhiên #{counter['n']:06d}.\n", 1)
        return {"prompt": p, "n_predict": n_predict, "ignore_eos": True, "temperature": 0.7, "seed": i,
                "cache_prompt": True}
    return make


async def warm_up(url: str, make, np_: int, timeout: float) -> list:
    return await asyncio.gather(*(complete(url, make(10_000 + rnd * 100 + k), timeout)
                                  for rnd in range(2) for k in range(np_)))


def cmd_sweep(a: argparse.Namespace) -> None:
    model = find_model(a.model, "*Q4_K_M*.gguf")
    make = payload_fn(a.prefix, a.n_predict)
    per_slot = 4096 if a.n_predict <= 512 else 8192
    curves = []
    for np_ in a.np:
        log = ROOT / "results" / "logs" / f"opt-sweep-{a.tag}-np{np_}.log"
        with llama_server(model, a.port, per_slot * np_, np_, kv_extra(a.kv), log=log) as (url, argv):
            warm = asyncio.run(warm_up(url, make, np_, a.warm_timeout))
            alone = asyncio.run(complete(url, make(19_999), a.timeout))
            if not alone.ok or not all(w.ok for w in warm):
                raise SystemExit(f"Warm-up lỗi: {[w.error for w in warm + [alone] if not w.ok][:2]}")
            print(f"-np {np_}: một request một mình TTFT {alone.ttft:.2f}s, cả request {alone.e2e:.2f}s, "
                  f"cache_n {alone.timings.get('cache_n')}")
            pts = []
            for rate in a.rates:
                res, wall = asyncio.run(run_open_loop(url, make, rate, a.n, seed=a.seed,
                                                      burstiness=a.burstiness, timeout=a.timeout))
                s = summarize(res, wall, a.slo_ttft, a.slo_itl, offered_rps=rate)
                pts.append({"rate": rate, **s,
                            "requests": [{k: x.row()[k] for k in ("ok", "ttft_s", "e2e_s", "prompt_n", "cache_n")}
                                         for x in res]})
                print(f"  -np {np_} rate {rate:6.3f}/s  p95 TTFT {s['ttft_p95_s'] or 0:7.2f}s  ITL p50 "
                      f"{(s['itl_p50_s'] or 0) * 1000:5.0f}ms  xong {s['achieved_rps']:.2f}/s  "
                      f"goodput {s['goodput_rps'] or 0:.3f}/s{'  ⚠ hàng chờ dài ra' if s['stable'] is False else ''}")
        curves.append({"np": np_, "ctx": per_slot * np_, "argv": [Path(argv[0]).name] + argv[1:],
                       "points": pts, "knee_rate": knee(pts, a.slo_ttft)})
    print(table([[c["np"], c["knee_rate"], max((p["goodput_rps"] or 0) for p in c["points"])] for c in curves],
                ["-np", "knee (req/s)", "goodput max (req/s)"]))
    save(f"{a.tag}.json", stamp(model=Path(model).name, slo={"ttft_p95_s": a.slo_ttft, "itl_s": a.slo_itl},
                                load={"kind": "open-loop poisson", "burstiness": a.burstiness, "n_per_rate": a.n,
                                      "n_predict": a.n_predict, "ignore_eos": True, "prefix": a.prefix,
                                      "seed": a.seed, "kv": a.kv}, rates=a.rates, curves=curves))


def cmd_price(a: argparse.Namespace) -> None:
    """Cost per 1M tokens at each measured knee: tokens = prompt + output per request, rent by the hour."""
    files = [ROOT / "results" / "sweep.json"] + sorted(OUT.glob("*.json"))
    rows = []
    for f in files:
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        for c in d.get("curves", []):
            k = c.get("knee_rate")
            if not k:
                continue
            tok_s = k * (a.prompt_tokens + a.out_tokens)
            rows.append({"source": f.stem, "np": c["np"], "knee_rate": k, "tokens_per_s": round(tok_s, 2),
                         "usd_per_1m": {f"{p:.2f}": round(p * 1e6 / (3600 * tok_s), 3) for p in a.price_per_hour}})
    print(table([[r["source"], r["np"], r["knee_rate"], r["tokens_per_s"]] +
                 [r["usd_per_1m"][f"{p:.2f}"] for p in a.price_per_hour] for r in rows],
                ["nguồn", "-np", "knee req/s", "token/s"] + [f"$/1M @ {p:.2f} $/h" for p in a.price_per_hour]))
    save("price.json", stamp(assumed_usd_per_hour=a.price_per_hour,
                             tokens_per_request=a.prompt_tokens + a.out_tokens, rows=rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("needle")
    p.add_argument("--models", nargs="+", default=["models/Qwen3-8B-Q4_K_M.gguf", "models/Qwen3-8B-Q8_0.gguf"])
    p.add_argument("--targets", nargs="+", type=int, default=[16384, 32768])
    p.add_argument("--port", type=int, default=8793)
    p.set_defaults(fn=cmd_needle)

    p = sub.add_parser("slots")
    p.add_argument("--model")
    p.add_argument("--np", nargs="+", type=int, default=[8, 16])
    p.add_argument("--cache-types", nargs="+", default=["f16", "q8_0"])
    p.add_argument("--port", type=int, default=8793)
    p.set_defaults(fn=cmd_slots)

    p = sub.add_parser("sweep")
    p.add_argument("--model")
    p.add_argument("--np", nargs="+", type=int, default=[8])
    p.add_argument("--rates", nargs="+", type=float, default=[0.1, 0.15, 0.2, 0.25])
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--n-predict", type=int, default=32)
    p.add_argument("--prefix", choices=["shared", "unique"], default="shared")
    p.add_argument("--kv", choices=["f16", "q8_0"], default="f16")
    p.add_argument("--burstiness", type=float, default=1.0)
    p.add_argument("--slo-ttft", type=float, default=2.0)
    p.add_argument("--slo-itl", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=22)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--warm-timeout", type=float, default=900.0, help="một lượt warm-up lạnh; -np 8 phải prefill 8 x 3k token")
    p.add_argument("--port", type=int, default=8793)
    p.add_argument("--tag", required=True)
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("price")
    p.add_argument("--price-per-hour", nargs="+", type=float, default=[0.10, 0.30, 0.60])
    p.add_argument("--prompt-tokens", type=int, default=3032)
    p.add_argument("--out-tokens", type=int, default=32)
    p.set_defaults(fn=cmd_price)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
