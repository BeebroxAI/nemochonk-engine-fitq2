# X post: NemoChonk Flash 422B, FITQ2 against EXL3

Images are in this folder, 2000 × 1125 PNG. `pagoda-exl3.html` and `pagoda-fitq2.html` are the scenes as the models wrote them.

## Post, images `speed.png` and `pagoda.png`

<!-- post -->
NemoChonk Flash 422B on one AMD desktop (2× R9700 + Strix Halo): FITQ2 against EXL3.

One chat: 67.5 vs 62.6 tok/s
Two chats: 94.0 vs 82.1
18K text read at 1,043 vs 913

Long task: one prompt, 60 turns, 34 minutes, one finished 3D pagoda in a single HTML file.
<!-- /post -->

## Reply 1

<!-- post -->
About the pagoda: EXL3 needed 51 minutes and 76 turns for the same prompt, on an older build of our engine.

The FITQ2 pagoda is the second of two runs. The first took 25 minutes and was less detailed. So both can finish a long task, but this doesn't show which is better.
<!-- /post -->

## Reply 2

<!-- post -->
Built on work by @MiaAI_lab (FITQ2 weights), Morrowmake (FITQ), jayleaton (drafter experts), turboderp (EXL3) and Mistral AI.

Engine: https://github.com/BeebroxAI/nemochonk-engine-fitq2
Weights: https://huggingface.co/BeebroxAI/NemoChonk-Flash-422B-A24B-Preview-FITQ2-R9700
<!-- /post -->

## Alt text

- `speed.png`: Speed of NemoChonk Flash 422B in tokens per second, EXL3 then FITQ2. One chat 62.6 and 67.5. Two chats 82.1 and 94.0. 18K-token text read at 913 and 1,043, 32K filler at 1,141 and 1,171. Beebrox logo.
- `pagoda.png`: Two 3D scenes from the same prompt. Left, EXL3: a white four-tier pagoda in front of the moon, 51 minutes, 76 turns, 101,275 output tokens, 1,184 lines. Right, FITQ2: a white four-tier pagoda on a floating island at dusk, with cherry trees, a lantern-lined path through a red gate, a red bridge and the moon behind it, 34 minutes, 60 turns, 81,269 output tokens, 1,014 lines. Beebrox logo.
