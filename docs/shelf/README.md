# On the shelf

Things we don't need now, but that may turn into something later. Nothing in the project waits for
them.

| What | Why it is here | What it could become |
|---|---|---|
| [Voice](VOICE.md): how he sounds, from the recordings | It would cost money | A map of his voices |
| [What fans believe](fan_beliefs.md): 30 things that fans and critics say about him | Nobody should have to guess before seeing results | A page where visitors say what they believe, and then see what the data says |
| Checking the models by hand: who raps which part, what a verse is about, whether a quote is meant, whether two songs belong together | It takes hours. Published facts, luck, and a second model do the checking now | The same questions, for visitors of the site |

## Ask the fans

Once the site is up, it can have a place where visitors answer questions like these, one click at a
time. Then what people think comes from the people who like his music, and it comes in by itself.

The pages for this were built once, with a passage or two and a few buttons each. They are in the
history of this repo:

```bash
git show 7a51232:src/stan/quotes/label.html
```

| Page | What it asks |
|---|---|
| `src/stan/quotes/label.html` | Does he quote his older song here? |
| `src/stan/meaning/label.html` | What is this verse about, and what did the models get wrong? |
| `src/stan/sections/label.html` | Who performs which part of this song? |

The game "Odd one out" already works for visitors. It only has to send its answers somewhere.
