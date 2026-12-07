# Gold set rubric v1 (visual look-alike)

This file is the exact instruction given to every judge, AI or human (CLAUDE.md rule 9).
Do not edit it after labelling starts: write `rubric_v2.md` instead and record which version
each label used.

## Task

Each contact sheet shows one **QUERY** item on the left and numbered **candidate** items on the
right. For every numbered candidate, answer one question:

> If a shopper liked the QUERY item, how good a "looks like this" suggestion is this candidate?

Rate each candidate on its own, against the query only. Do not compare candidates with each
other, and do not try to guess which search system found them (the order is random).

## Grades

| Grade | Name | Meaning |
|---|---|---|
| 3 | Near-identical look | Same kind of item and same silhouette, same colour family and same pattern (or both plain). A direct substitute. |
| 2 | Strong look-alike | Same kind of item and a similar silhouette, and clearly shares the colour **or** the pattern. Differences are noticeable but minor. |
| 1 | Weak | Same broad kind of item (e.g. both tops, both shoes), but it looks clearly different: different colour **and** pattern, or a clearly different silhouette. |
| 0 | Not similar | A different kind of item, or nothing in common visually. |

"Kind of item" is judged from the picture (a vest top and a T-shirt can both be "tops"), not
from catalogue names. "Silhouette" means shape and cut: length, sleeves, neckline, fit, heel
height, and so on.

## Ignore

- Background, lighting, photo crop, whether a model wears the item, and pose.
- Small items in the photo that are not the product (e.g. the trousers under a sold top).
- Size, brand, price, and any text you cannot see in the image.

## When unsure

- Between two grades: choose the **lower** one.
- Image missing, broken, or the product cannot be seen: grade `null` and say why in `note`.

## Output (one JSON object per candidate)

```json
{"query_id": 108775015, "tile": 7, "grade": 2, "note": ""}
```

`note` is optional; use it for `null` grades and for hard cases.
