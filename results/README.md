# Held-out questions and answers

[Public model card](https://huggingface.co/pathrossse/mobydick-qlora) · [Source passages and raw answers](evaluation.json)

Both models received the same passage and question. Each reference was generated from a page excluded from training. We compared trimmed outputs to the reference and checked whether each answer was a contiguous source span of at most 45 words.

| Measure | Qwen2.5-1.5B-Instruct | With LoRA |
| --- | ---: | ---: |
| Exact reference match | 0/8 | 6/8 |
| Verbatim span | 0/8 | 7/8 |

The adapted model missed the reference on pages 27 and 286. A matching span can still be irrelevant. These eight questions test generation with the passage supplied. Live retrieval adds another potential source of error.

## PDF page 27

**Why did Ishmael decide to embark on his whaling voyage?**

| Output | Text |
| --- | --- |
| Reference | And, doubtless, my going on this whaling voyage, formed part of the grand programme of Providence that was drawn up a long time ago. |
| Base | The invisible police officer of the Fates influenced him in an "unaccountable" way. |
| Adapted | I take it that this part of the bill must have run something like this: ‘GRAND CONTESTED ELECTION FOR THE PRESIDENCY OF THE UNITED STATES. |

## PDF page 117

**What did Mrs. Hussey wear as a necklace, and what unique item did Hosea Hussey have bound in his account books?**

| Output | Text |
| --- | --- |
| Reference | Hussey wore a polished necklace of codfish vertebra; and Hosea Hussey had his account books bound in superior old shark-skin. |
| Base | Mrs. Hussey wore a polished necklace of codfish vertebra, and Hosea Hussey had his account books bound in superior old shark-skin. |
| Adapted | Hussey wore a polished necklace of codfish vertebra; and Hosea Hussey had his account books bound in superior old shark-skin. |

## PDF page 145

**Does Queequeg suffer from dyspepsia?**

| Output | Text |
| --- | --- |
| Reference | I then asked Queequeg whether he himself was ever troubled with dyspepsia; expressing the idea very plainly, |
| Base | I then asked Queequeg whether he himself was ever troubled with dyspepsia; expressing the idea very plainly, "Hell is an idea first born on an undigested apple-dumpling." |
| Adapted | I then asked Queequeg whether he himself was ever troubled with dyspepsia; expressing the idea very plainly, |

## PDF page 232

**What is the typical accommodation arrangement for mates and harpooners aboard whale ships compared to merchant vessels?**

| Output | Text |
| --- | --- |
| Reference | Hence, in whale-ships and merchantmen alike, the mates have their quarters with the captain; and so, too, in most of the American whalers the harpooneers are lodged in the after part of the ship. |
| Base | The mates have their quarters with the captain, and harpooneers are lodged in the after part of the ship, sharing meals in the captain's cabin and sleeping in a place indirectly connected to it. |
| Adapted | Hence, in whale-ships and merchantmen alike, the mates have their quarters with the captain; and so, too, in most of the American whalers the harpooneers are lodged in the after part of the ship. |

## PDF page 255

**What action does Ahab take immediately after receiving the hammer from the mate?**

| Output | Text |
| --- | --- |
| Reference | Receiving the top-maul from Starbuck, he advanced towards the main-mast with the hammer uplifted in one |
| Base | He advances towards the main-mast with the hammer uplifted in one hand. |
| Adapted | Receiving the top-maul from Starbuck, he advanced towards the main-mast with the hammer uplifted in one |

## PDF page 286

**What unique characteristic does the narrator describe about the character's weapon used in the confrontation with Moby Dick?**

| Output | Text |
| --- | --- |
| Reference | No turbaned Turk, no hired Venetian or Malay, could have smote him with more seeming malice. |
| Base | No supported answer found. |
| Adapted | That intangible malignity which has been from the beginning; to whose dominion even the modern Christians ascribe one-half of the worlds; which the ancient Ophites of the east reverenced in their statue devil;—Ahab did not fall down and worship it like them; but deliriously transferring its idea to the abhorred white whale, he pitted himself, all mutilated, against it. |

## PDF page 666

**What action did Dr. Bunger take immediately after being introduced to Ahab?**

| Output | Text |
| --- | --- |
| Reference | But, at his superior’s introduction of him to Ahab, he politely bowed, and straightway went on to do his captain’s bidding. |
| Base | Bunger bowed and went on to do his captain's bidding. |
| Adapted | But, at his superior’s introduction of him to Ahab, he politely bowed, and straightway went on to do his captain’s bidding. |

## PDF page 773

**What did Starbuck do before leaving the place?**

| Output | Text |
| --- | --- |
| Reference | The yet levelled musket shook like a drunkard’s arm against the panel; Starbuck seemed wrestling with an angel; but turning from the door, he placed the death-tube in its rack, and left the place. |
| Base | Starbuck seemed wrestling with an angel. |
| Adapted | The yet levelled musket shook like a drunkard’s arm against the panel; Starbuck seemed wrestling with an angel; but turning from the door, he placed the death-tube in its rack, and left the place. |
