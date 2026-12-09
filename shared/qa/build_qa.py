#!/usr/bin/env python3
"""Generate the fixed common-sense QA bank (base + unseen rewording).

usage: build_qa.py OUTDIR      -> OUTDIR/base-qa.jsonl, OUTDIR/gen-qa.jsonl
Each line: {"id", "topic", "q", "answers": [accepted answer fragments]}.
Answers are matched case-insensitively as substrings after normalisation.
"""
import json, os, sys

# (topic, fact, [base questions], [reworded questions], answers)
FACTS = [
 ("geography", "capital", ["What is the capital of France?", "France's capital city is", "Which city is the capital of France?"],
  ["Name the capital of France.", "The capital city of the country whose capital is Paris is"], ["paris"]),
 ("geography", "capital", ["What is the capital of Japan?", "Japan's capital is"], ["Which city serves as Japan's capital?"], ["tokyo"]),
 ("geography", "capital", ["What is the capital of Italy?"], ["Name Italy's capital city."], ["rome"]),
 ("geography", "capital", ["What is the capital of Egypt?"], ["Which city is Egypt's capital?"], ["cairo"]),
 ("geography", "capital", ["What is the capital of Australia?"], ["Australia's capital city is called"], ["canberra"]),
 ("geography", "capital", ["What is the capital of Canada?"], ["Which city is the capital of Canada?"], ["ottawa"]),
 ("geography", "capital", ["What is the capital of Brazil?"], ["Brazil's capital is"], ["brasilia"]),
 ("geography", "capital", ["What is the capital of Spain?"], ["Name the capital of Spain."], ["madrid"]),
 ("geography", "continent", ["On which continent is Egypt?"], ["Egypt lies on the continent of"], ["africa"]),
 ("geography", "ocean", ["What is the largest ocean on Earth?"], ["The biggest ocean is"], ["pacific"]),
 ("geography", "river", ["What is the longest river in the world?"], ["The world's longest river is the"], ["nile"]),
 ("geography", "mountain", ["What is the highest mountain in the world?"], ["The tallest mountain on Earth is"], ["everest"]),
 ("geography", "desert", ["What is the largest hot desert in the world?"], ["The biggest hot desert is the"], ["sahara"]),
 ("geography", "planet", ["Which planet is closest to the Sun?"], ["The planet nearest the Sun is"], ["mercury"]),
 ("geography", "planet", ["Which is the largest planet in our solar system?"], ["The biggest planet is"], ["jupiter"]),
 ("geography", "planet", ["How many planets are in the solar system?"], ["The solar system has"], ["eight", "8"]),
 ("geography", "country", ["What is the largest country by land area?"], ["The country with the most land is"], ["russia"]),
 ("geography", "country", ["Which country has the most people?"], ["The most populous country is"], ["india", "china"]),
 ("history", "year", ["In what year did World War II end?"], ["World War II ended in the year"], ["1945"]),
 ("history", "person", ["Who was the first president of the United States?"], ["The first US president was"], ["washington"]),
 ("history", "person", ["Who discovered penicillin?"], ["Penicillin was discovered by"], ["fleming"]),
 ("history", "event", ["When did the Berlin Wall fall?"], ["The Berlin Wall fell in"], ["1989"]),
 ("history", "person", ["Who wrote the Declaration of Independence?"], ["The Declaration of Independence was mainly written by"], ["jefferson"]),
 ("history", "event", ["Which empire built the Colosseum?"], ["The Colosseum was built by the"], ["roman"]),
 ("history", "event", ["When was the first man on the Moon?"], ["The first Moon landing happened in"], ["1969"]),
 ("history", "person", ["Who painted the Mona Lisa?"], ["The Mona Lisa was painted by"], ["leonardo", "da vinci"]),
 ("history", "event", ["What wall divided Berlin during the Cold War?"], ["During the Cold War Berlin was split by the"], ["berlin wall"]),
 ("history", "person", ["Who invented the telephone?"], ["The telephone was invented by"], ["bell"]),
 ("science", "biology", ["What gas do plants absorb from the air?"], ["Plants take in"], ["carbon dioxide", "co2"]),
 ("science", "biology", ["What is the largest organ of the human body?"], ["The biggest human organ is the"], ["skin"]),
 ("science", "chemistry", ["What is the chemical symbol for water?"], ["Water's chemical formula is"], ["h2o"]),
 ("science", "chemistry", ["What is the chemical symbol for gold?"], ["Gold's chemical symbol is"], ["au"]),
 ("science", "physics", ["What is the speed of light in a vacuum?"], ["Light travels in vacuum at about"], ["300,000", "299,792", "186,000"]),
 ("science", "physics", ["What force keeps planets in orbit around the Sun?"], ["Planets are held in orbit by"], ["gravity"]),
 ("science", "biology", ["What is the powerhouse of the cell?"], ["Energy in a cell is made by the"], ["mitochond"]),
 ("science", "biology", ["How many chambers does the human heart have?"], ["The human heart has"], ["four", "4"]),
 ("science", "physics", ["What is the boiling point of water in Celsius at sea level?"], ["At sea level water boils at"], ["100"]),
 ("science", "biology", ["What organ pumps blood through the body?"], ["Blood is pumped by the"], ["heart"]),
 ("science", "chemistry", ["What is the most abundant gas in the atmosphere?"], ["The most common gas in air is"], ["nitrogen"]),
 ("science", "biology", ["What do bees make?"], ["Bees produce"], ["honey"]),
 ("life", "animal", ["What animal is known as the king of the jungle?"], ["The king of the jungle is the"], ["lion"]),
 ("life", "animal", ["How many legs does a spider have?"], ["A spider has"], ["eight", "8"]),
 ("life", "food", ["What fruit is yellow and monkeys like it?"], ["A yellow fruit that monkeys eat is the"], ["banana"]),
 ("life", "animal", ["What is the fastest land animal?"], ["The fastest animal on land is the"], ["cheetah"]),
 ("life", "time", ["How many days are in a week?"], ["A week has"], ["seven", "7"]),
 ("life", "time", ["How many months have 31 days?"], ["The number of months with 31 days is"], ["seven", "7"]),
 ("life", "transport", ["What vehicle flies in the sky and has wings?"], ["A machine that flies with wings is an"], ["airplane", "aeroplane", "plane"]),
 ("life", "body", ["How many fingers does a normal person have on one hand?"], ["One hand usually has"], ["five", "5"]),
 ("life", "weather", ["What falls from clouds when it rains?"], ["Rain is made of"], ["water"]),
 ("life", "animal", ["What is a baby cat called?"], ["A young cat is called a"], ["kitten"]),
 ("life", "plant", ["What part of a plant is usually green and makes food?"], ["Leaves help a plant"], ["leaf", "leaves", "photosynthesis", "food"]),
 ("life", "kitchen", ["What kitchen appliance keeps food cold?"], ["Food is kept cold in a"], ["fridge", "refrigerator"]),
]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    base, gen = [], []
    b = g = 0
    for topic, kind, qs, rews, answers in FACTS:
        for q in qs:
            b += 1
            base.append({"id": f"b{b:03d}", "topic": topic, "kind": kind, "q": q, "answers": answers})
        for q in rews:
            g += 1
            gen.append({"id": f"g{g:03d}", "topic": topic, "kind": kind, "q": q, "answers": answers})
    for name, rows in (("base-qa.jsonl", base), ("gen-qa.jsonl", gen)):
        with open(os.path.join(out, name), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"base {len(base)} gen {len(gen)} -> {out}")


if __name__ == "__main__":
    main()
