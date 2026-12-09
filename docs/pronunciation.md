# Custom pronunciations

Names of characters and places, invented words, foreign terms: a text-to-speech model guesses how to read them
and is often wrong. A pronunciation dictionary tells it how, once for the whole book.

## The file

A plain-text file next to the book, in UTF-8:

- `book.pronounce.txt` for the book `book.epub`;
- `pronounce.txt` in the same folder for a whole series. The book's own file wins where both have the word.

One entry per line, `word = how to read it`. `#` starts a comment. Matching is by whole word, ignoring case.

```
# respelling: works with every engine
Kvothe      = Quothe
Eld'rin     = EL-drin

# stress: + before the stressed vowel, or ' right after it
Mirandel    = Mir+andel

# * keeps any ending: Tolkien's, Tolkiens
Tolkien*    = Tolkeen

# phonemes for the local engine | respelling for the online ones
Kvothe      = /K W OW1 TH/ | Quothe

# Russian: the same marks
замок       = зам+ок
```

In the studio the same text is edited under **Pronunciations** in the book details; it is saved by itself.
On the command line the file is found automatically; `--pronounce FILE` uses another one (repeat the option for
several files, a later file overrides an earlier one).

## Forms of a word

Enter every form yourself (`замок`, `замка`, `замку`). Stress often moves between forms, and no program can guess
the forms of an invented name. A `*` at the end of the word is a shortcut for names whose stem does not change
(`Фолиокс*` covers `Фолиокса`, `Фолиоксом`). An exact entry always beats a `*` one. In English the possessive
`'s` needs no entry: `Kvothe` also covers `Kvothe's`.

## What to write on the right

| Form | Example | Works with |
|---|---|---|
| Respelling | `Kvothe = Quothe` | every engine |
| Stress | `Mir+andel`, `зам+ок` | the local engines; online engines and VoxCPM2 read the plain word |
| Phonemes | `/K W OW1 TH/` | the local engines; VoxCPM2 reads a respelling made from one word's phonemes |
| Phonemes with a fallback | `/K W OW1 TH/ \| Quothe` | phonemes locally, the respelling elsewhere (and on VoxCPM2) |

**Stress.** Put `+` before the stressed vowel (`Mir+andel`) or `'` right after it (`Mira'ndel`); `´` after the vowel
works too. Both forms are turned into what the local model follows: an apostrophe after the vowel in a Latin word, a
combining acute (U+0301) in a Cyrillic one. In our listening tests an apostrophe right after the stressed vowel (`Mi'randel`) moved the stress of an English
name, while an apostrophe after the whole syllable (`Miran'del`) did not and sometimes doubled a syllable
(`Thalas'sar` → "Thalassassar"), so do not use it. Russian takes the same marks (`зам+ок`, `замо'к`) and also one
capital vowel (`замОк`). Online engines would read a mark aloud, so they get the word without it. The model does not
always follow a mark: listen before rendering the whole book.

**Phonemes** are CMU/ARPAbet symbols separated by spaces: consonants `B CH D DH F G HH JH K L M N NG P R S SH T TH V
W Y Z ZH`, vowels `AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW` with a stress digit (`1` primary, `2` secondary,
`0` none). CosyVoice 3 has tokens for them. In our tests `[K][W][OW1][TH]` was read as "Quoth", but a symbol is
sometimes dropped (the `V` of `K V OW1 TH`), so treat phonemes as a fine-tuning tool and check by ear. With an
online engine and no respelling after `|`, the word is read as written and a warning is shown.

VoxCPM2 has no phoneme input (it babbles the tokens), so it gets the respelling, without stress marks, like an online
engine. For one word given only as phonemes it reads a respelling made from them (`Ebrokh = /EH B R AA1 K/` →
"Eh-brahk"); a phrase given only as phonemes is read as written, with a warning.

## Finding the names

```bash
folivox names book.epub            # print the names: capitalised words that are not ordinary words
folivox names book.epub --write    # add the new ones to book.pronounce.txt
```

Every line comes out as `Name = Name   # 12x` (the number of occurrences): replace the right-hand side with how
to read it. Words already in the file are skipped. `--min N` and `--limit N` change the thresholds. Not for Chinese,
Japanese and Korean, which have no capitals.

## Trying it

In the studio, **Try it by ear** sits right under the list. The text field shows exactly what will be read:

- **Pick sentences from my book** fills it with sentences of the book that contain the first entries of your list,
  in the order of the list. A word the book never uses is read on its own, and the studio says which ones.
- Or type any sentence of your own.
- **▶ Listen** reads that text with your pronunciations, with the voice and engine chosen below. It takes about
  half a minute and is not added to the audiobook (an online engine bills this small test). With an empty field
  it picks the sentences first.

On the command line the dictionary applies to previews: `folivox book.epub --preview 400 -c 1`.
After a change only the fragments whose text changed are read again; everything else stays in the cache.

At the high QA level every word on the list that a fragment uses, and every name of the book, must be heard: the
recogniser's word has to sound like the spelling or the respelling (`Zarathustra` or `Zah-rah-thoos-trah`), or the take is made
again. A misreading that only moves the stress cannot be heard this way.

Quality control compares the recording with the respelled text, never with phoneme markup, so a respelling does
not cause pointless retakes; at every level a listed word also passes when the recogniser writes its spelling.

## Checking by ear

Whisper often writes a misread name as the real name ("Persy-phone" comes out as Persephone), so no text check can
catch it. In English books a phoneme recogniser can listen to each word on the list in every kept fragment: it
compares the sounds around the word with those of the respelling (or the entry's phonemes, the safest way to write a
name espeak-ng would misread). On a test set it caught 21 of 28 misread names, 8 of them ones Whisper wrote as the
real name, and flagged 4 of 48 good readings. It only warns: the render says which chapter and fragment to listen
to, and the take is kept.

It is off by default. Turn it on with `--qa-phonemes cuda` (about 0.6 GB on the card, 0.04-0.07 s a word) or `cpu`
(a few tenths of a second a word), or for the studio too with `FOLIVOX_QA_PHONEMES` or `phonemes` under `[qa]` in
config.toml. `cuda` needs that room next to the reader and Whisper: on a 12 GB card Fish S2 and Drama 3 leave none,
so use `cpu` with them. It needs:

- the `phonemes` extra (`pip install 'folivox[phonemes]'`: torch and transformers, which the installers already put
  in);
- the `espeak-ng` program (in the Docker image; `apt install espeak-ng`, `brew install espeak-ng` elsewhere;
  without it the check turns itself off with a warning);
- the model wav2vec2-xlsr-53-espeak-cv-ft (Apache-2.0), a 1.26 GB download on first use.

## Limits

- An entry works inside one fragment; a multi-word entry (`Mount Doom = Mownt Doom`) does not match across a
  sentence boundary.
- Entries are replaced in one pass: `A = B` and `B = C` do not chain.
- Errors in a line (a missing `=`, an unknown phoneme) are shown as warnings and that line is skipped; the render
  does not stop.
