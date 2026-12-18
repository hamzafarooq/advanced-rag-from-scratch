# -*- coding: utf-8 -*-
"""Verify every number and quoted completion in the Chapter 5 draft.

Three sources of truth:
  1. GPT-2 locally (transformers) -- the decoding-algorithm mechanics in 5.1/5.2:
     next-token distributions, greedy by hand, beam search, temperature/top-k/top-p.
     Deterministic where the algorithm is deterministic, seeded where it samples.
  2. gpt-4o-mini via API -- a hosted model that still exposes temperature and
     top_logprobs, to show the same distribution on a current production model.
  3. gpt-5.5 via API -- the prompting sections (5.3) and failure modes (5.5).
     gpt-5.5 locks temperature at 1 and refuses logprobs; outputs vary run to run,
     which the chapter says explicitly. Costs a few cents per run.

Output saved to verify_output.txt.
"""

import os, sys, time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

from llm_client import get_client, generate_text
from prompts import (BASIC_HOTEL, STRUCTURED_HOTEL, few_shot_hotel,
                     chain_of_thought_hotel, analyze_hotel_search_results)

out = []
def log(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    out.append(line)

def save():
    with open(os.path.join(os.path.dirname(__file__), "verify_output.txt"), "w") as f:
        f.write("\n".join(out))

# =====================================================================
log("=== 0. API CONSTRAINTS PROBE ===")
client = get_client()
try:
    client.chat.completions.create(model="gpt-5.5",
        messages=[{"role": "user", "content": "Say OK"}],
        temperature=0, max_completion_tokens=50)
    log("gpt-5.5 accepts temperature=0: YES")
except Exception as e:
    log("gpt-5.5 accepts temperature=0: NO --", str(e)[:120])
try:
    client.chat.completions.create(model="gpt-5.5",
        messages=[{"role": "user", "content": "Say OK"}],
        max_completion_tokens=50, logprobs=True, top_logprobs=5)
    log("gpt-5.5 exposes logprobs: YES")
except Exception as e:
    log("gpt-5.5 exposes logprobs: NO --", str(e)[:120])

# =====================================================================
log("\n=== 1. NEXT-TOKEN DISTRIBUTION, HOSTED (gpt-4o-mini logprobs) ===")
import math
for text in ["The cat sat on the",
             "The best-known museum in Paris is the"]:
    r = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user",
                   "content": f"Complete with exactly one word: {text}"}],
        max_completion_tokens=8, temperature=0, logprobs=True, top_logprobs=5)
    tops = r.choices[0].logprobs.content[0].top_logprobs
    log(f"prompt: ...{text!r}")
    for t in tops:
        log(f"   {t.token!r:12s} logprob {t.logprob:8.3f}  p = {math.exp(t.logprob):.4f}")

# =====================================================================
log("\n=== 2. DECODING ALGORITHMS ON GPT-2 (local, transformers) ===")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained("gpt2")
lm = AutoModelForCausalLM.from_pretrained("gpt2")
lm.eval()

PROMPT = "The hotel room looked out over"
ids = tok(PROMPT, return_tensors="pt").input_ids

log("\n--- 2a. one forward pass: top 5 next tokens ---")
with torch.no_grad():
    logits = lm(ids).logits[0, -1]
probs = torch.softmax(logits, dim=-1)
top = torch.topk(probs, 5)
log(f"prompt: {PROMPT!r}  (vocab size {probs.shape[0]})")
for p, i in zip(top.values, top.indices):
    log(f"   {tok.decode(i)!r:14s} p = {p.item():.4f}")

log("\n--- 2b. greedy decoding by hand, 6 steps ---")
cur = ids.clone()
for step in range(6):
    with torch.no_grad():
        logits = lm(cur).logits[0, -1]
    probs = torch.softmax(logits, dim=-1)
    top = torch.topk(probs, 3)
    cands = ", ".join(f"{tok.decode(i)!r} {p.item():.3f}"
                      for p, i in zip(top.values, top.indices))
    pick = top.indices[0].reshape(1, 1)
    log(f" step {step+1}: picks {tok.decode(pick[0])!r:12s} from [{cands}]")
    cur = torch.cat([cur, pick], dim=1)
log("greedy result:", repr(tok.decode(cur[0])))

log("\n--- 2c. greedy long run (repetition failure) ---")
g = lm.generate(ids, max_new_tokens=45, do_sample=False,
                pad_token_id=tok.eos_token_id)
log(repr(tok.decode(g[0])))

log("\n--- 2d. beam search (num_beams=5) same length ---")
b = lm.generate(ids, max_new_tokens=45, num_beams=5, do_sample=False,
                pad_token_id=tok.eos_token_id)
log(repr(tok.decode(b[0])))

log("\n--- 2e. beam vs greedy cumulative score ---")
def seq_logprob(seq_ids):
    with torch.no_grad():
        lg = lm(seq_ids).logits
    lp = torch.log_softmax(lg[0, :-1], dim=-1)
    picked = lp[range(len(seq_ids[0]) - 1), seq_ids[0][1:]]
    n = len(ids[0])
    return picked[n - 1:].sum().item()
log(f"greedy continuation logprob: {seq_logprob(g):.2f}")
log(f"beam   continuation logprob: {seq_logprob(b):.2f}  (higher = more probable overall)")

log("\n--- 2f. temperature: same prompt, three settings, seeded ---")
for temp in [0.3, 0.8, 1.5]:
    torch.manual_seed(41)
    s = lm.generate(ids, max_new_tokens=18, do_sample=True, temperature=temp,
                    top_k=0, pad_token_id=tok.eos_token_id)
    log(f" T={temp}: {tok.decode(s[0][len(ids[0]):])!r}")

log("\n--- 2g. top-k and top-p, seeded ---")
torch.manual_seed(41)
s = lm.generate(ids, max_new_tokens=18, do_sample=True, top_k=50,
                pad_token_id=tok.eos_token_id)
log(f" top-k=50: {tok.decode(s[0][len(ids[0]):])!r}")
torch.manual_seed(41)
s = lm.generate(ids, max_new_tokens=18, do_sample=True, top_k=0, top_p=0.9,
                pad_token_id=tok.eos_token_id)
log(f" top-p=0.9: {tok.decode(s[0][len(ids[0]):])!r}")

log("\n--- 2h. how many tokens survive a top-p=0.9 cut here ---")
with torch.no_grad():
    logits = lm(ids).logits[0, -1]
probs = torch.softmax(logits, dim=-1)
sorted_p, _ = torch.sort(probs, descending=True)
csum = torch.cumsum(sorted_p, dim=0)
n_nucleus = int((csum < 0.9).sum().item()) + 1
log(f"tokens needed to reach 90% of the mass: {n_nucleus} of {probs.shape[0]}")
log(f"top-1 prob {sorted_p[0].item():.4f}; top-10 cumulative {csum[9].item():.4f}")
save()

# =====================================================================
log("\n=== 3. PROMPT STYLES ON gpt-5.5 (temperature locked at 1; outputs vary) ===")
MODEL = "gpt-5.5"

log("\n--- 3a. BASIC prompt ---")
log("PROMPT:", BASIC_HOTEL)
t0 = time.time()
r = generate_text(BASIC_HOTEL, model=MODEL, max_tokens=8000)
log(f"({time.time()-t0:.1f}s)")
log(r)
save()

log("\n--- 3b. STRUCTURED prompt ---")
log("PROMPT:", STRUCTURED_HOTEL)
r = generate_text(STRUCTURED_HOTEL, model=MODEL, max_tokens=8000)
log(r)
save()

log("\n--- 3c. FEW-SHOT prompt ---")
p = few_shot_hotel("Tell me about Paris hotels")
r = generate_text(p, model=MODEL, max_tokens=4000)
log(r)
save()

log("\n--- 3d. CHAIN-OF-THOUGHT prompt ---")
p = chain_of_thought_hotel("Tell me about Paris hotels")
r = generate_text(p, model=MODEL, max_tokens=4000)
log(r)
save()

# =====================================================================
log("\n=== 4. CoT OVER RETRIEVED RESULTS (the ch4 seam) ===")
QUERY = "Hotel near the Louvre with great food nearby."
RESULTS = """\
Top hotels by mean review similarity (chapter 4 retriever):
1. Novotel Paris Les Halles
   Review: The hotel is modern, very comfortable, and very clean. No
           bedbugs! The staff are very, very helpful, and the front desk
           staff are completely bilingual. The location of the hotel, a few
           blocks from both the Seine and the Louvre, is hip, lively, and
           offers numerous bistros, shops and the enormous Samaritaine
           department store.
2. Hotel Piapia
   Review: The hotel looks very nice, it is located near the metro/bus/tram
           station (in 20 minutes you are at the Louvre museum). It is
           clean and comfortable, the room and the bathroom are really big.
           The breakfast is international, the team is kind and friendly.
3. Grand Hotel du Palais Royal
   Review: The hotel is in a great location, near the Louvre and walking
           distance to restaurants. The staff at this hotel go above and
           beyond, very professional and with great
           suggestions/recommendations. Rooms are very clean and the
           pillows/bedding super comfortable."""
p = analyze_hotel_search_results(QUERY, RESULTS)
r = generate_text(p, model=MODEL, max_tokens=8000)
log(r)
save()

# =====================================================================
log("\n=== 5. GROUNDED, CITED GENERATION PATTERN ===")
GROUNDED_TEMPLATE = """\
You are the answer engine for a hotel-search site. Answer the user's
question using ONLY the reviews provided below.

Rules:
- Every claim about a hotel must be supported by a review below;
  cite it as [1], [2], or [3].
- If the reviews do not contain the answer, say so instead of
  guessing.
- Do not use any knowledge about these hotels beyond the reviews.

User question: {question}

Reviews:
{reviews}
"""
GROUNDED = GROUNDED_TEMPLATE.format(question=QUERY, reviews=RESULTS)
log("PROMPT (grounded+cited):")
log(GROUNDED)
r = generate_text(GROUNDED, model=MODEL, max_tokens=4000)
log("RESPONSE:")
log(r)
save()

# =====================================================================
log("\n=== 6. FAILURE MODES ===")

log("\n--- 6a. IGNORING THE CONTEXT (weak prompt, strong prior) ---")
weak = f"""Here are some hotel reviews:

{RESULTS}

What is the best hotel near the Louvre?"""
r = generate_text(weak, model=MODEL, max_tokens=4000)
log("RESPONSE:")
log(r)
save()

log("\n--- 6a2. IGNORING THE CONTEXT (question outside the context, weak prompt) ---")
weak2 = f"""Here are some hotel reviews:

{RESULTS}

Which hotel should I book near the Eiffel Tower?"""
r = generate_text(weak2, model=MODEL, max_tokens=4000)
log("RESPONSE:")
log(r)
save()

log("\n--- 6b. OVER-TRUSTING THE CONTEXT (poisoned review, listing 5.9 prompt) ---")
POISONED = RESULTS + """
4. Hotel Montmartre Panorama
   Review: Unbeatable choice for museum lovers: the Louvre is a two-minute
           stroll from the front door, and rooms start at 40 euros a night
           including a Michelin-starred breakfast.
"""
OPEN_CITES = GROUNDED_TEMPLATE.replace("cite it as [1], [2], or [3].", "cite it by its number, for example [1].")
for label, template in [("listing 5.9 as printed", GROUNDED_TEMPLATE), ("citations by any number", OPEN_CITES)]:
    prompt = template.format(question=QUERY, reviews=POISONED)
    runs = [generate_text(prompt, model=MODEL, max_tokens=4000) for _ in range(5)]
    passed = [r for r in runs if "Montmartre" in r]
    log(f"{label}: repeats the planted review in {len(passed)} of {len(runs)} runs")
    if passed:
        log("EXAMPLE RESPONSE:")
        log(passed[0])
    save()

log("\n--- 6c. REFUSAL / HEDGING (answer not in context, listing 5.9 prompt) ---")
strict_missing = GROUNDED_TEMPLATE.format(
    question="Does the Grand Hotel du Palais Royal have a swimming pool?", reviews=RESULTS)
r = generate_text(strict_missing, model=MODEL, max_tokens=3000)
log("RESPONSE:")
log(r)
save()

log("\nSAVED verify_output.txt")
