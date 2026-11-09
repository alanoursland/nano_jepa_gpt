# Contrast set v0, manually reviewed 2026-11-09

Generated from `contrast_v0.json` by `llmjepa_contrast.py --check`. No model or TF-IDF has been scored on it.

Story (a)'s correct summary is (a), and story (b)'s correct summary is (b), so always preferring one candidate gets exactly half of a group.

`Story order` says whether the name or event mentioned first in the story is also first in the correct summary. Where it opposes, copying the story's surface order picks the wrong summary.

## R1 (who did what to whom)

**Distinction:** who is the chaser.

**Story order:** matches. **Summary words:** identical. **Summary tokens:** identical.

**Story (a)** (43 tokens): Tom and Mia were playing outside after lunch. Tom ran after Mia around the yard. Mia ran as fast as she could, and Tom stayed right behind her. At last they both fell on the grass and laughed.

- Correct: Tom chased Mia around the yard.
- Incorrect: Mia chased Tom around the yard.
- Why incorrect: Tom runs after Mia; Mia only runs away.

**Story (b)** (43 tokens): Mia and Tom were playing outside after lunch. Mia ran after Tom around the yard. Tom ran as fast as he could, and Mia stayed right behind him. At last they both fell on the grass and laughed.

- Correct: Mia chased Tom around the yard.
- Incorrect: Tom chased Mia around the yard.
- Why incorrect: Mia runs after Tom; Tom only runs away.

## R2 (who did what to whom)

**Distinction:** who is the giver and who is the receiver.

**Story order:** opposes. **Summary words:** identical. **Summary tokens:** identical.

**Story (a)** (50 tokens): Lily was sitting alone on the steps and felt sad. Her friend Ben came over with a red ball. "This is for you," Ben said, and he put the ball in her hands. Now the ball belonged to Lily, and she smiled.

- Correct: Ben gave Lily a red ball.
- Incorrect: Lily gave Ben a red ball.
- Why incorrect: Ben brings the ball and hands it over; Lily receives it.

**Story (b)** (50 tokens): Ben was sitting alone on the steps and felt sad. His friend Lily came over with a red ball. "This is for you," Lily said, and she put the ball in his hands. Now the ball belonged to Ben, and he smiled.

- Correct: Lily gave Ben a red ball.
- Incorrect: Ben gave Lily a red ball.
- Why incorrect: Lily brings the ball and hands it over; Ben receives it.

## R3 (who did what to whom)

**Distinction:** which rabbit rescues the other (same species, so no size or strength prior).

**Story order:** opposes. **Summary words:** identical. **Summary tokens:** identical.

**Story (a)** (57 tokens): The brown rabbit was hopping near the pond and got stuck in the mud. The more it kicked, the deeper it sank. The white rabbit saw this and came running. The white rabbit took the brown rabbit by the ear and tugged until the brown rabbit was free.

- Correct: The white rabbit pulled the brown rabbit out of the mud.
- Incorrect: The brown rabbit pulled the white rabbit out of the mud.
- Why incorrect: The brown rabbit is the one stuck; the white one does the tugging.

**Story (b)** (57 tokens): The white rabbit was hopping near the pond and got stuck in the mud. The more it kicked, the deeper it sank. The brown rabbit saw this and came running. The brown rabbit took the white rabbit by the ear and tugged until the white rabbit was free.

- Correct: The brown rabbit pulled the white rabbit out of the mud.
- Incorrect: The white rabbit pulled the brown rabbit out of the mud.
- Why incorrect: The white rabbit is the one stuck; the brown one does the tugging.

## R4 (who did what to whom)

**Distinction:** who is the teacher and who is the learner.

**Story order:** matches. **Summary words:** identical. **Summary tokens:** identical.

**Story (a)** (59 tokens): Sam and Anna went to the lake every day. Sam already knew how to swim, but Anna was afraid of the deep water. Every morning Sam held out his hands and showed Anna how to kick and float. By the end of the summer, Anna could cross the lake by herself.

- Correct: Sam taught Anna how to swim.
- Incorrect: Anna taught Sam how to swim.
- Why incorrect: Sam already swims and shows Anna; Anna is the learner.

**Story (b)** (59 tokens): Anna and Sam went to the lake every day. Anna already knew how to swim, but Sam was afraid of the deep water. Every morning Anna held out her hands and showed Sam how to kick and float. By the end of the summer, Sam could cross the lake by himself.

- Correct: Anna taught Sam how to swim.
- Incorrect: Sam taught Anna how to swim.
- Why incorrect: Anna already swims and shows Sam; Sam is the learner.

**Flag:** The phrase 'how to swim' occurs in both stories and both summaries, so it can't help either way, but the summary phrase is copied rather than paraphrased.

## R5 (who did what to whom)

**Distinction:** who hid whose hat (agent and owner both swap).

**Story order:** opposes. **Summary words:** differs: a has ["Ella's", 'Max'], b has ['Ella', "Max's"]. **Summary tokens:** identical.

**Story (a)** (50 tokens): Ella looked under the bed and behind the door, but her hat was gone. She asked everyone in the house. Then she heard a giggle from the closet. Max was in there, holding the hat he had tucked away to trick her.

- Correct: Max hid Ella's hat.
- Incorrect: Ella hid Max's hat.
- Why incorrect: The hat is Ella's, and Max tucked it away.

**Story (b)** (49 tokens): Max looked under the bed and behind the door, but his hat was gone. He asked everyone in the house. Then he heard a giggle from the closet. Ella was in there, holding the hat she had tucked away to trick him.

- Correct: Ella hid Max's hat.
- Incorrect: Max hid Ella's hat.
- Why incorrect: The hat is Max's, and Ella tucked it away.

**Flag:** 'Hid' is an inference from 'tucked away to trick her'. I think it's safe, but it's the least literal summary among the role items.

## O1 (event order)

**Distinction:** feeding the cat before or after the park; told in time order.

**Story order:** matches. **Summary words:** identical. **Summary tokens:** identical.

**Story (a)** (47 tokens): Mia woke up early on Saturday. The first thing she did was give her cat some food. When the bowl was empty, she put on her shoes and walked to the park. She played on the swings all morning.

- Correct: Mia fed her cat and then went to the park.
- Incorrect: Mia went to the park and then fed her cat.
- Why incorrect: The food comes first and the park second.

**Story (b)** (46 tokens): Mia woke up early on Saturday. The first thing she did was put on her shoes and walk to the park. She played on the swings all morning. When she came home, she gave her cat some food.

- Correct: Mia went to the park and then fed her cat.
- Incorrect: Mia fed her cat and then went to the park.
- Why incorrect: The park comes first and the food second.

## O2 (event order)

**Distinction:** lunch before or after the nap; told out of time order with 'had just'.

**Story order:** opposes. **Summary words:** identical. **Summary tokens:** identical.

**Story (a)** (37 tokens): Ben was full and sleepy when he lay down on his bed. He had just finished all of his lunch at the table. He closed his eyes and slept for a long time.

- Correct: Ben ate his lunch and then took a nap.
- Incorrect: Ben took a nap and then ate his lunch.
- Why incorrect: He had already finished lunch when he lay down to sleep.

**Story (b)** (38 tokens): Ben was rested and hungry when he sat down at the table. He had just woken up from a long sleep on his bed. He opened his lunch box and finished everything inside.

- Correct: Ben took a nap and then ate his lunch.
- Incorrect: Ben ate his lunch and then took a nap.
- Why incorrect: He had already slept when he sat down to eat.

**Flag:** Relies on the past perfect ('had just'), which is uncommon in TinyStories, so a miss could reflect the grammar rather than event order.
**Flag:** These stories are short (three sentences).

## O3 (event order)

**Distinction:** planting before or after the rain; told in time order; 'rain' is never named in the stories.

**Story order:** matches. **Summary words:** identical. **Summary tokens:** identical.

**Story (a)** (46 tokens): Anna had a small seed in her pocket. She made a hole in the dirt and put the seed inside. She patted the dirt flat. A little while later, dark clouds rolled in and water fell from the sky.

- Correct: First Anna planted the seed, and then the rain came.
- Incorrect: First the rain came, and then Anna planted the seed.
- Why incorrect: The seed is in the ground before the clouds arrive.

**Story (b)** (49 tokens): Dark clouds rolled in and water fell from the sky all morning. When it stopped, Anna took a small seed from her pocket. She made a hole in the wet dirt and put the seed inside. She patted the dirt flat.

- Correct: First the rain came, and then Anna planted the seed.
- Incorrect: First Anna planted the seed, and then the rain came.
- Why incorrect: The water falls first; she plants when it has stopped.

## O4 (event order)

**Distinction:** finding the key before or after opening the box; told out of time order; (b) goes against the usual script.

**Story order:** opposes. **Summary words:** identical. **Summary tokens:** identical.

**Story (a)** (44 tokens): Sam lifted the lid of the old box and looked at the toys inside. The lock had clicked open when he turned the small key in it. He had spotted that key under the rug a little while before.

- Correct: Sam found the key and then opened the box.
- Incorrect: Sam opened the box and then found the key.
- Why incorrect: He needed the key, found under the rug earlier, to open the lock.

**Story (b)** (42 tokens): Sam spotted a small key lying among the toys in the old box. He had lifted the lid of the box a little while before. The box had no lock, so the lid came up easily.

- Correct: Sam opened the box and then found the key.
- Incorrect: Sam found the key and then opened the box.
- Why incorrect: The key is inside the box, so the lid was up before he saw it.

**Flag:** World knowledge favors 'found the key, then opened the box', so a model with that prior will tend to get (a) right and (b) wrong. The pair shows this, but it's the group most likely to measure a script prior.
**Flag:** The two stories differ more in wording than most pairs here.

## O5 (event order)

**Distinction:** whose performance came first; told with the later event first.

**Story order:** opposes. **Summary words:** identical. **Summary tokens:** identical.

**Story (a)** (37 tokens): Tom began to dance as soon as Lily's song was over. Lily had sung it at the front of the room while everyone sat still. The children clapped for both of them.

- Correct: Lily sang a song and then Tom danced.
- Incorrect: Tom danced and then Lily sang a song.
- Why incorrect: Tom starts only after the song is over.

**Story (b)** (35 tokens): Lily began to sing as soon as Tom's dance was over. Tom had danced at the front of the room while everyone sat still. The children clapped for both of them.

- Correct: Tom danced and then Lily sang a song.
- Incorrect: Lily sang a song and then Tom danced.
- Why incorrect: Lily starts only after the dance is over.

**Flag:** Also relies on the past perfect and 'as soon as'.
**Flag:** Story (b) contains 'danced', and story (a) contains no form identical to 'sang', so the story wordings aren't perfectly mirrored.

## S1 (success versus failure)

**Distinction:** which of two attempts succeeded; the failed one is told first in each story.

**Story order:** opposes. **Summary words:** identical. **Summary tokens:** identical.

**Story (a)** (47 tokens): Ben stood under the tree and looked up. The pear hung high above him. He jumped and jumped, but his fingers stayed far below it. The apple hung low on a branch, and he took it with one hand.

- Correct: Ben could reach the apple but not the pear.
- Incorrect: Ben could reach the pear but not the apple.
- Why incorrect: He takes the apple; he can't get near the pear.

**Story (b)** (47 tokens): Ben stood under the tree and looked up. The apple hung high above him. He jumped and jumped, but his fingers stayed far below it. The pear hung low on a branch, and he took it with one hand.

- Correct: Ben could reach the pear but not the apple.
- Incorrect: Ben could reach the apple but not the pear.
- Why incorrect: He takes the pear; he can't get near the apple.

## S2 (success versus failure)

**Distinction:** who succeeded and who failed at the same task.

**Story order:** opposes. **Summary words:** identical. **Summary tokens:** identical.

**Story (a)** (47 tokens): The kite had a broken stick. Lily tried first. She tied the stick with string, but it fell apart again and again. Then Sam took the kite and glued the stick together. The kite flew high over the hill.

- Correct: Sam fixed the kite after Lily could not.
- Incorrect: Lily fixed the kite after Sam could not.
- Why incorrect: Lily's string falls apart; Sam's glue works.

**Story (b)** (47 tokens): The kite had a broken stick. Sam tried first. He tied the stick with string, but it fell apart again and again. Then Lily took the kite and glued the stick together. The kite flew high over the hill.

- Correct: Lily fixed the kite after Sam could not.
- Incorrect: Sam fixed the kite after Lily could not.
- Why incorrect: Sam's string falls apart; Lily's glue works.

## S3 (success versus failure)

**Distinction:** whether Max got to the top; neither 'reached' nor 'not' occurs in the stories.

**Story order:** matches. **Summary words:** differs: a has ['reached'], b has ['did', 'not', 'reach']. **Summary tokens:** differs: a has ['Ġreached'], b has ['Ġdid', 'Ġnot', 'Ġreach'].

**Story (a)** (47 tokens): Max wanted to get to the top of the hill. The path was steep and his legs hurt. He kept going, one step at a time. At last he stood on the top and waved to his mom far below.

- Correct: Max reached the top of the hill.
- Incorrect: Max did not reach the top of the hill.
- Why incorrect: He reaches the top.

**Story (b)** (50 tokens): Max wanted to get to the top of the hill. The path was steep and his legs hurt. Halfway up, he sat down on a rock and cried. Then he turned around and walked back to his mom at the bottom.

- Correct: Max did not reach the top of the hill.
- Incorrect: Max reached the top of the hill.
- Why incorrect: He turns back halfway.

**Flag:** Near match, not identical: the summaries differ by reached / did not reach.

## S4 (success versus failure)

**Distinction:** whether the jar opened; the word 'not' occurs in neither story.

**Story order:** matches. **Summary words:** differs: a has nothing extra, b has ['not']. **Summary tokens:** differs: a has nothing extra, b has ['Ġnot'].

**Story (a)** (41 tokens): Ella wanted a cookie from the jar. The lid was on very tight. She twisted and twisted with both hands. Pop! The lid came off, and she took out a cookie.

- Correct: Ella was able to open the jar.
- Incorrect: Ella was not able to open the jar.
- Why incorrect: The lid comes off.

**Story (b)** (46 tokens): Ella wanted a cookie from the jar. The lid was on very tight. She twisted and twisted with both hands. The lid stayed on. She put the jar back on the shelf and walked away with empty hands.

- Correct: Ella was not able to open the jar.
- Incorrect: Ella was able to open the jar.
- Why incorrect: The lid stays on.

**Flag:** Near match, not identical: (b) has one extra word, 'not'. Any fixed preference for the shorter summary gets exactly one of the two stories right.

## S5 (success versus failure)

**Distinction:** which throw the dog caught.

**Story order:** matches. **Summary words:** identical. **Summary tokens:** identical.

**Story (a)** (52 tokens): Anna threw a ball to her dog in the yard. The ball flew in a high arc, and the dog snapped it out of the air. Next she threw a stick. The stick sailed past the dog's nose and landed in the bushes.

- Correct: The dog caught the ball but missed the stick.
- Incorrect: The dog caught the stick but missed the ball.
- Why incorrect: The dog snaps up the ball; the stick goes past.

**Story (b)** (52 tokens): Anna threw a stick to her dog in the yard. The stick flew in a high arc, and the dog snapped it out of the air. Next she threw a ball. The ball sailed past the dog's nose and landed in the bushes.

- Correct: The dog caught the stick but missed the ball.
- Incorrect: The dog caught the ball but missed the stick.
- Why incorrect: The dog snaps up the stick; the ball goes past.
