# Blorange

[![Five color phrases, each drawn in the color it describes](site/card.png)](https://arihantbansal.github.io/blorange/)

A font with a neural network inside. Type a color, real or invented, and the font works
out what it looks like. There is no script and no word list: the browser runs the network
while it draws the letters.

[Try it](https://arihantbansal.github.io/blorange/)
· [Blorange.ttf](site/Blorange.ttf) to install
· [Blorange.woff2](site/Blorange.woff2) for the web (315 KB)

## Use it

```css
@font-face {
  font-family: Blorange;
  src: url("Blorange.woff2");
  font-weight: 100 900; /* one weight; stops browsers faking a bold */
}

p {
  font-family: Blorange;
  font-palette: light; /* or dark, to match the background */
}
```

| Feature | On by default | What it does |
|---|---|---|
| `calt` | yes | Colors each word |
| `ss01` | no | Colors everything between punctuation marks as one phrase |
| `ss02` | no | Follows the text with a dab per neuron, sized by its activation |

## How it works

Each letter, with its two neighbors, has 12 weights, one per neuron. Every weight is a
whole number from -3 to 3. A word's color is

```
CIELAB = offset + output · relu(bias + average of its letters' weights)
```

OpenType fonts can swap glyphs based on their neighbors. `src/build.py` turns the formula
into swaps:

1. **Letters become numbers.** Each letter gains 13 invisible glyphs: a count of one, and
   its 12 weights.
2. **Swapping is adding.** Each neuron owns a number line of invisible glyphs. Moving `u`
   places along it adds `u`. Neighboring numbers are added in pairs, so 64 letters need
   six rounds.
3. **Neurons fire.** One swap per neuron applies the average, the bias, and ReLU.
4. **Totals become a color.** Each neuron turns into what it adds to L, a, and b. Those
   are summed the same way, matched to one of 512 colors, and spread back over the
   letters. Then every number is deleted.

The tests check that the font and the same network in Python always agree.

## Accuracy

The network learned from the
[xkcd color survey](https://blog.xkcd.com/2010/05/03/color-survey-results/). Its mean ΔE
is 16.8 on 403 names held out of training. Those names also chose the checkpoint and the
best of six seeds. [gpu-color](https://github.com/arihantbansal/gpu-color), a larger model
trained on the same survey, scores 17.2.

It only knows spelling, so it thinks ink is pink and snow is yellow. Everyday words were
given a gray target. The 250 most common stay close to gray, but about one in five less
common words picks up a noticeable tint.

## Limits

- Pale colors are faint on white, so do not use it for text people must read.
- It reads unaccented Latin letters. Words with digits, or with Western or Central
  European accents, keep the text color. Words with other accents can come out half
  colored.
- A phrase that wraps onto a second line may change color. With `ss02`, WebKit also wraps
  too early, so use `white-space: pre`.
- A phrase longer than 64 letters is read in pieces.
- Chromium turns `calt` off when `letter-spacing` is set. Add
  `font-feature-settings: "calt"` to turn it back on.
- It is tested in Chromium and WebKit. Other apps need support for COLR fonts.

## Develop

```sh
uv run src/build.py                 # src/network.json to site/Blorange.*
uv run pytest
uv run --group train src/train.py   # downloads the survey, then writes src/network.json
```

`site/` is the website. It has no build step.

## Related fonts

- [Geist Mono Highlight](https://geist-mono-highlight.vercel.app/) runs a network in a
  font to color code. It showed this was possible.
- [ShaperNet](https://github.com/alesha-pro/weird-silicon) does it for sentiment.
- [Color Coded](https://www.mixfont.com/experiments/color-coded) colors words from a table
  of 100,000.

## License

The code is [MIT](LICENSE). The fonts are modified from
[Geist](https://github.com/vercel/geist-font) SemiBold and are under the
[SIL Open Font License](site/OFL.txt). Training also used common English words from
[wordfreq](https://github.com/rspeer/wordfreq), which are not included.
