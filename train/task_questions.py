"""Questions for the tasksource tasks whose prompt only says "label the following", so that the instruction carries the task.

Each entry: a pattern for the task name, questions, and the label that means yes (or None). The questions of an entry
with a yes label are yes/no questions; the other questions of such a task ask for the label itself.
"""

import re

NLI = [
    "Going by `text_a`, is `text_b` true, false or open?",
    "What does `text_a` say about the claim in `text_b`?",
    "Does `text_b` follow from `text_a`, contradict it, or neither?",
]
FOLLOWS = ["Does `text_b` follow from `text_a`?", "If `text_a` is true, must `text_b` be true?"]
HATE = ["Is this hate speech?", "Does this text attack people because of who they are?"]

ENTRIES = [
    (r"CONDAQA", ["What does the passage in `text_a` answer to the question in `text_b`?"], None),
    (
        r"CREAK|com2sense|cycic",
        ["Is this statement true?", "Does this make sense in the real world?"],
        ("True", "true"),
    ),
    (
        r"HatemojiBuild|dynahate|ethos/binary|hate_speech18|tweet_eval/hate|tweets_hate|implicit-hate",
        HATE,
        ("hate-speech", "hate", "hate speech"),
    ),
    (r"hate_speech_offensive", ["Is this hate speech, only offensive language, or neither?"], None),
    (r"tweet_eval/offensive", ["Is this post offensive?"], ("offensive",)),
    (
        r"jigsaw|toxic|toxigen",
        ["Is this comment toxic?", "Would this message make people leave a discussion?"],
        ("toxic",),
    ),
    (r"ethos/multilabel", ["Answer the question in `text_b` about the comment in `text_a`."], ("yes",)),
    (
        r"amazon_counterfactual",
        ["Does the review describe something that did not happen, such as a wish or a what-if?"],
        ("counterfactual",),
    ),
    (r"amazon_polarity", ["Is this product review positive?"], ("positive",)),
    (
        r"^apt$|parade|glue/mrpc",
        ["Do the two texts say the same thing?", "Is `text_b` a paraphrase of `text_a`?"],
        ("paraphrase", "equivalent"),
    ),
    (r"glue/qqp", ["Do these two questions ask the same thing?"], ("duplicate",)),
    (r"github-issue", ["Are these two issues about the same problem?"], ("similar issues",)),
    (r"circa", ["What does the reply in `text_b` mean as an answer to the question in `text_a`?"], None),
    (
        r"citation_intent|scicite",
        ["Why does the author cite the other work here?", "What is the purpose of this citation?"],
        None,
    ),
    (r"clutrr", ["How are the two people in `text_b` related, going by the story in `text_a`?"], None),
    (
        r"commonsense_qa_2|strategy-qa",
        ["What is the answer to this question or claim?", "Is the answer yes?"],
        ("yes", "True"),
    ),
    (r"dbpedia", ["What kind of thing does this text describe?"], None),
    (r"defeasible", ["Does the new fact in `text_b` make the conclusion in `text_a` more or less likely?"], None),
    (r"dnd_style_intents", ["What does the player want to do with this line?"], None),
    (r"ethics/commonsense|scruples", ["Is what the writer did morally acceptable?"], ("acceptable",)),
    (r"ethics/justice", ["Is the reason given here fair and reasonable?"], ("reasonable",)),
    (r"ethics/virtue", ["Does the person in `text_a` show the character trait in `text_b`?"], ("trait shown",)),
    (r"feasibilityQA", ["Is the statement in `text_b` right, given `text_a`?"], ("True",)),
    (r"fever-evidence", ["Is the evidence in `text_b` about the claim in `text_a`?"], ("related",)),
    (r"few_rel", ["Does the sentence in `text_a` express the relation in `text_b`?"], ("positive",)),
    (r"nli_fever", ["Does the evidence in `text_b` support the claim in `text_a`, contradict it, or neither?"], None),
    (r"fool-me-twice|vitaminc", ["Does the evidence support the claim?"], None),
    (
        r"glue/cola",
        ["Is this sentence correct English?", "Would a native speaker accept this sentence?"],
        ("acceptable",),
    ),
    (r"headline_cause", ["Did one of these events cause the other?"], None),
    (r"health_fact", ["How true is this health claim?"], None),
    (r"hope_edi", ["Is this comment hopeful and encouraging?"], None),
    (r"hyperpartisan", ["Is this article strongly one-sided in its politics?"], ("hyperpartisan",)),
    (r"insincere", ["Is this a real question, or a statement dressed up as one?"], None),
    (
        r"it-support-tickets",
        ["Which team should handle this ticket?", "Where should this support ticket be routed?"],
        None,
    ),
    (r"ledgar", ["What is this contract clause about?", "Which kind of provision is this?"], None),
    (r"scotus", ["Which area of law is this court decision about?"], None),
    (r"obj_number|subj_number", ["Is the {kind} of the main clause singular or plural?"], None),
    (r"past_present", ["Is the main verb in the past or the present tense?"], None),
    (r"logical-fallacy", ["Which mistake in reasoning does this text make?"], None),
    (r"missing-item", ["What is the answer to the question at the end of the text?"], None),
    (r"satisfiability", ["Can all of these statements be true at the same time?"], ("consistent",)),
    (r"nlgraph", ["Is the answer to the question about this graph yes?"], ("True",)),
    (r"numer_sense", ["Which number word belongs at <mask>?"], None),
    (r"open_question_type", ["What kind of answer does this question ask for?"], None),
    (r"poem_sentiment", ["What is the mood of this line of poetry?"], None),
    (
        r"mrda|switchboard|maptask|silicone",
        ["What is the speaker doing with this line?", "Which kind of dialogue turn is this?"],
        None,
    ),
    (r"persuasiveness-claimtype", ["Is the claim in `text_a` about a fact, a value or a policy?"], None),
    (r"persuasiveness-eloquence", ["How well is this argument written?"], None),
    (r"persuasiveness-premisetype", ["What kind of support does `text_b` give for the claim in `text_a`?"], None),
    (r"persuasiveness-relevance", ["How relevant is `text_b` to the claim in `text_a`?"], None),
    (r"persuasiveness-specificity", ["How specific is the argument in `text_a` and `text_b`?"], None),
    (r"persuasiveness-strength", ["How strong is the argument that `text_b` makes for `text_a`?"], None),
    (r"squinky-formality", ["How formal is this sentence?"], None),
    (r"squinky-implicature", ["How much does this sentence leave unsaid?"], None),
    (r"squinky-informativeness", ["How much information does this sentence give?"], None),
    (r"verifiability", ["Can this statement be checked, and does it come from the writer's own experience?"], None),
    (r"rumoureval", ["How does the reply in `text_b` react to the post in `text_a`?"], None),
    (r"exaggeration", ["Does the second text exaggerate, downplay or match the first?"], None),
    (r"(?i)scinli", ["How does the second sentence of the paper relate to the first?"], None),
    (r"sciie", ["How is the term in [[ ]] related to the term in << >>?"], None),
    (r"sem_eval_2010", ["How are the two marked words e1 and e2 related?"], None),
    (r"seahorse", ["Answer the question about the summary."], None),
    (r"sharc", ["Given the rules in `text_a`, what is the answer to the user in `text_b`?"], None),
    (r"sms_spam", ["Is this text message spam?"], ("spam",)),
    (r"snips", ["What does the user want?", "Which intent is this request?"], None),
    (r"spartqa-yn", ["What does the scene in `text_a` answer to the question in `text_b`?"], None),
    (r"stepgame", ["Where is the first object in `text_b` relative to the other one, going by `text_a`?"], None),
    (r"super_glue/wic", ["Does the word mean the same thing in both sentences?"], ("same meaning",)),
    (r"trec", ["What kind of thing does this question ask for?"], None),
    (r"tweet_eval/emoji", ["Which emoji did the writer add to this post?"], None),
    (r"tweet_eval/sentiment", ["What is the mood of this post?", "Is the writer positive, negative or neutral?"], None),
    (r"twentyquestions", ["What is the true answer to the question about the subject?"], None),
    (r"utilitarianism", ["Is the comparison made here right?"], ("true",)),
    (r"wice", ["How far does the evidence support the claim?"], None),
    (r"yahoo_answers", ["Which topic does this question belong to?"], None),
    (r"babi_nli|recast", FOLLOWS, ("entailed",)),
    (r"proofwriter|ruletaker|PARARULE|pararule", ["What do the facts and rules in `text_a` say about `text_b`?"], None),
]


def question_for(task, labels, rng):
    """(question, yes label or None) for a task without its own question, or None when nothing fits."""
    for pattern, asked, yes in ENTRIES:
        if re.search(pattern, task):
            kind = "object" if "obj_" in task else "subject"
            found = next((x for x in labels if yes and x in yes), None)
            return rng.choice(asked).replace("{kind}", kind), found
    low = {x.lower().replace("_", "-").replace(" ", "-") for x in labels}
    if "entailment" in low:
        if len(labels) == 2 and not low & {"contradiction"}:
            return rng.choice(FOLLOWS), next(x for x in labels if x.lower() == "entailment")
        return rng.choice(NLI), None
    return None
