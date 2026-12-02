import importlib
import subprocess
from pathlib import Path


def metric_class(package, module, name):
    return getattr(importlib.import_module(f"{package}.{module}.{module}"), name)


def cider_score(package, references, predictions):
    score, _ = metric_class(package, "cider", "Cider")().compute_score(references, predictions)
    return float(score)


def meteor_score(jar, references, predictions):
    # Use METEOR's language-independent profile for Vietnamese syllables.
    command = [
        "java", "-Xmx512m", "-Dfile.encoding=UTF-8", "-jar", str(jar.resolve()),
        "-", "-", "-stdio", "-l", "other",
    ]
    separator = " ||| "

    def exchange(process, fields):
        process.stdin.write(separator.join(fields) + "\n")
        process.stdin.flush()
        response = process.stdout.readline()
        if not response:
            raise RuntimeError("METEOR exited without returning a score")
        return response.strip()

    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
    ) as process:
        stats = []
        for image_id, refs in references.items():
            captions = [caption.replace("|||", " ") for caption in refs + predictions[image_id]]
            stats.append(exchange(process, ["SCORE", *captions]))
        process.stdin.write(separator.join(["EVAL", *stats]) + "\n")
        process.stdin.flush()
        scores = [process.stdout.readline() for _ in range(len(stats) + 1)]
        if not scores[-1]:
            raise RuntimeError("METEOR exited without returning the corpus score")
        return float(scores[-1])


def evaluate(package, references, predictions, meteor_jar=None):
    bleu, _ = metric_class(package, "bleu", "Bleu")(4).compute_score(references, predictions)
    rouge, _ = metric_class(package, "rouge", "Rouge")().compute_score(references, predictions)
    if meteor_jar is None:
        module = importlib.import_module(f"{package}.meteor.meteor")
        meteor_jar = Path(module.__file__).with_name("meteor-1.5.jar")
    scores = {f"BLEU-{index}": float(score) for index, score in enumerate(bleu, start=1)}
    scores["ROUGE-L"] = float(rouge)
    scores["CIDEr"] = cider_score(package, references, predictions)
    scores["METEOR"] = meteor_score(meteor_jar, references, predictions)
    return scores
