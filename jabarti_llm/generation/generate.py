import torch

from jabarti_llm.generation.sampling import sample
from jabarti_llm.data.chat import format_chat, system_for


def banned_ngram_tokens(generated, n):
    """Tokens that would complete an n-gram already present in `generated`."""
    if n < 2 or len(generated) < n - 1:
        return []
    prefix = tuple(generated[-(n - 1):])
    return [generated[i + n - 1] for i in range(len(generated) - n + 1)
            if tuple(generated[i:i + n - 1]) == prefix]


def apply_repetition_controls(logits, generated, config):
    """Penalise / forbid repeats among the generated tokens only. Returns new logits."""
    penalty = getattr(config, "repetition_penalty", 1.0)
    n = getattr(config, "no_repeat_ngram_size", 0)
    if (penalty == 1.0 and n < 2) or not generated:
        return logits
    logits = logits.clone()
    if penalty != 1.0:
        idx = torch.tensor(sorted(set(generated)), device=logits.device)
        vals = logits[idx]
        logits[idx] = torch.where(vals > 0, vals / penalty, vals * penalty)
    banned = banned_ngram_tokens(generated, n)
    if banned:
        logits[torch.tensor(sorted(set(banned)), device=logits.device)] = float("-inf")
    return logits


@torch.no_grad()
def generate_ids(model, prompt_ids, config, eos_id=None, device=None):
    """Continue prompt_ids, returning prompt and continuation together.

    One sequence at a time. Batched generation needs left-padding and an
    attention mask to keep short prompts from polluting long ones -- real
    complexity that teaches nothing new about sampling.
    """
    model.eval()
    device = device or next(model.parameters()).device

    generator = None
    if config.seed is not None:
        generator = torch.Generator(device=device).manual_seed(config.seed)

    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    max_seq_len = model.config.max_seq_len

    next_input = ids
    kv_caches = None
    prompt_len = len(prompt_ids)
    generated = []

    for _ in range(config.max_new_tokens):
        if ids.size(1) >= max_seq_len:
            break

        logits, loss, updated_caches = model(
            next_input, kv_cache=kv_caches, use_cache=config.use_cache
        )

        kv_caches = updated_caches

        # (1, T, vocab) -> (vocab,): only the last position predicts the next token
        step_logits = apply_repetition_controls(logits[0, -1], generated, config)
        next_id = sample(step_logits, config, generator=generator)
        generated.append(next_id)

        ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)

        if eos_id is not None and next_id == eos_id:
            break

        if config.use_cache:
            next_input = ids[:, -1:]    # just the newest token
        else:
            next_input = ids

    return ids[0].tolist()

    # ids.tolist()      →  [[2, 11, 12, 13, 99]]   nested: a list of sequences
    # ids[0].tolist()   →   [2, 11, 12, 13, 99]    flat: one sequence of ints


def generate(model, tokenizer, prompt, config, device=None, chat: bool=False):
    """Continue a prompt, returning only the newly generated text.

    The prompt is prefixed with [BOS] because training wrapped every document
    that way (ch08); a model given a bare first token is being asked to
    continue from a state it never saw.

    chat=True treats the prompt as a question and wraps it in the same
    [SYS] ... [USER] ... [ASST] template finetuning used, for the same reason.
    """

    if not chat:
        prompt_ids = [tokenizer.BOS] + tokenizer.encode(prompt)
    else:
        prompt_ids, _ = format_chat(tokenizer, prompt, system=system_for(prompt))

    produced_ids = generate_ids(
        model, prompt_ids, config, eos_id=tokenizer.EOS, device=device
    )

    response_ids = produced_ids[len(prompt_ids):]
    return tokenizer.decode(response_ids)