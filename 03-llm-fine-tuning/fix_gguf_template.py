#!/usr/bin/env python3
"""
fix_gguf_template.py -- replace the chat template Unsloth Studio embeds in an
exported GGUF with the template from LiquidAI's official LFM2.5-350M GGUF.

    pip install gguf llama-cpp-python huggingface_hub
    python fix_gguf_template.py practice01_studio_export.gguf practice01.gguf

Why: the F16 GGUF exported from Studio answered correctly through Studio's own
llama-server, and through llama-cpp-python when given a hand-built ChatML
prompt, but through llama-cpp-python's create_chat_completion() (what
model_report/main.py calls) it produced junk such as '""""' and
'label)normal)' -- 20/20 parse failures.  The official GGUF's template renders
the same ChatML text and works with that call.  Only the tokenizer.chat_template
metadata string changes; the weights are byte-for-byte the same.
"""

import subprocess
import sys

from gguf import GGUFReader
from huggingface_hub import hf_hub_download

OFFICIAL_REPO = "LiquidAI/LFM2.5-350M-GGUF"
OFFICIAL_FILE = "LFM2.5-350M-Q8_0.gguf"


def official_template() -> str:
    path = hf_hub_download(OFFICIAL_REPO, OFFICIAL_FILE)
    field = GGUFReader(path).fields["tokenizer.chat_template"]
    return bytes(field.parts[field.data[0]]).decode()


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python fix_gguf_template.py <studio_export.gguf> <fixed.gguf>")
    src, dst = sys.argv[1], sys.argv[2]
    subprocess.run(["gguf-new-metadata", src, dst, "--chat-template", official_template(), "--force"],
                   check=True, stdout=subprocess.DEVNULL)

    # Same call model_report makes, on a fixed example flow.
    from llama_cpp import Llama
    m = Llama(dst, n_ctx=4096, verbose=False)
    probe = ("Classify this UNSW-NB15 network flow.\nFlow:\nproto=tcp\nservice=smtp\nstate=FIN\n"
             "Reply with only one JSON object, no other text: "
             '{"label": "normal" or "attack", "type": "<one Type>"}')
    out = m.create_chat_completion(messages=[{"role": "user", "content": probe}],
                                   max_tokens=40, temperature=0)
    print(f"wrote {dst}; probe reply: {out['choices'][0]['message']['content']!r}")


if __name__ == "__main__":
    main()
