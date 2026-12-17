"""Generate the SYNTHETIC sample dataset data/survey_responses.csv (no real people).
Run:  python scripts/generate_sample.py
"""
import random
from pathlib import Path

import pandas as pd

random.seed(37)
N = 180

TOPICS = {
 "teaching": (["The teachers explain difficult topics in a very clear way.",
               "Lecturers are approachable and always ready to help after class.",
               "The teaching quality in my department is excellent.",
               "Classes are interactive and the faculty uses real examples.",
               "Mentors give useful feedback that helps students improve."],
              ["Some lessons feel rushed and the syllabus is not explained properly.",
               "Teaching is mostly reading slides, which is boring.",
               "Faculty changes happen too often and continuity is lost.",
               "Feedback on assignments arrives very late.",
               "A few teachers do not clear doubts during class."]),
 "facilities": (["The library and labs are well equipped and clean.",
                 "The campus is green and the classrooms are comfortable.",
                 "The new computer lab has fast machines and good software.",
                 "Sports ground and gym facilities are really good.",
                 "Smart classrooms make lessons easier to follow."],
                ["The wifi keeps dropping and the labs have broken computers.",
                 "Classrooms are crowded and the fans or air conditioning often fail.",
                 "Washrooms are not cleaned regularly and need urgent repair.",
                 "The library closes too early and has too few seats.",
                 "Parking space is very limited and the building lifts are often out of order."]),
 "communication": (["The office replies quickly to our emails and calls.",
                    "Regular updates through the app keep everyone informed.",
                    "Counsellors and coordinators are supportive and easy to reach.",
                    "Parent-teacher meetings are well organised and useful.",
                    "The helpdesk solves problems without delay."],
                   ["Nobody answers our queries and we are sent from one desk to another.",
                    "Important notices reach us at the last minute or not at all.",
                    "There is no clear person to contact for complaints.",
                    "Management rarely listens to staff suggestions.",
                    "Messages in the group are confusing and often contradict each other."]),
 "fees": (["The fee structure is reasonable for what is offered.",
           "Scholarships and instalment plans have really helped our family.",
           "Good value for money compared with other institutions.",
           "Fee payment is simple and the receipts are clear."],
          ["The fees are too high and keep increasing every year.",
           "There are hidden charges for exams, labs and events.",
           "Fee payment portal fails often and late fines are unfair.",
           "Salary revisions do not match the rising workload and costs.",
           "Books and uniforms are too expensive."]),
 "workload": (["The schedule is balanced and leaves time for self study.",
               "Assignments are meaningful and the deadlines are fair.",
               "Flexible timetables help me manage work and family."],
              ["Too many assignments and exams at the same time cause a lot of stress.",
               "The timetable leaves no free time and we are always exhausted.",
               "Extra duties and paperwork keep staff working late every day.",
               "Homework load is heavy and my child is anxious about tests.",
               "Pressure before exams is unbearable and there is little counselling support."]),
 "food": (["The canteen food is tasty and fairly priced.",
           "Healthy meal options are available every day."],
          ["Canteen food is oily and the portions are small.",
           "The cafeteria is dirty and the queues are too long.",
           "Drinking water points are often empty."]),
 "activities": (["Clubs, cultural fests and sports events are the best part.",
                 "Workshops and guest talks give great exposure.",
                 "The annual day and competitions build confidence."],
                ["There are very few clubs or events for us.",
                 "Sports periods are cancelled for extra classes.",
                 "Hardly any career guidance or industry visits are arranged."]),
 "transport": (["The school bus service is punctual and safe.",
                "Drivers are disciplined and routes are convenient."],
               ["Buses are late and overcrowded every morning.",
                "Bus routes do not cover our area and the fare is high.",
                "Evening transport is not available for late classes."]),
 "safety": (["Security at the gate is strict and I feel safe on campus.",
             "Staff look after students very well and discipline is fair."],
            ["Stray dogs and poor lighting near the hostel make evenings feel unsafe.",
             "Visitors enter the campus without proper checks.",
             "Bullying is not handled seriously enough."]),
}
WEIGHTS = {
 "Student": dict(teaching=5, facilities=4, communication=2, fees=2, workload=5, food=4, activities=4, transport=1, safety=2),
 "Staff":   dict(teaching=1, facilities=4, communication=5, fees=3, workload=5, food=1, activities=1, transport=1, safety=2),
 "Parent":  dict(teaching=3, facilities=2, communication=5, fees=5, workload=2, food=1, activities=2, transport=4, safety=4),
}
OPENERS = {"Student": ["", "", "Honestly, ", "As a student, ", "In my opinion, "],
           "Staff": ["", "", "From the staff side, ", "Speaking as a team member, ", "In my experience, "],
           "Parent": ["", "", "As a parent, ", "For my child, ", "We feel that "]}
QUESTIONS = ["What do you like most about the institution?",
             "What is the one thing we should improve?",
             "Any other comments or suggestions?"]

def sentence(topic, tone):
    return random.choice(TOPICS[topic][0 if tone == "pos" else 1])

rows = []
for i in range(1, N + 1):
    group = random.choices(["Student", "Staff", "Parent"], weights=[5, 2, 3])[0]
    q = QUESTIONS[(i - 1) % 3]
    tone = "pos" if q == QUESTIONS[0] else "neg" if q == QUESTIONS[1] else random.choice(["pos", "neg", "neg"])
    topic = random.choices(list(WEIGHTS[group]), weights=list(WEIGHTS[group].values()))[0]
    opener = random.choice(OPENERS[group])
    first = sentence(topic, tone)
    text = opener + (first[0].lower() + first[1:] if opener else first)
    if random.random() < 0.15:  # answers that fit two themes
        t2 = random.choice([t for t in TOPICS if t != topic])
        text = text + " " + sentence(t2, tone)
    if text[:1].islower():
        pass
    text = text[0].upper() + text[1:]
    sat = random.choice([4, 5, 5, 4, 3]) if tone == "pos" else random.choice([1, 2, 2, 3, 3])
    rows.append([f"R{i:03d}", group, q, text, sat])

# edge cases: one-word / very short answers
short = {5: "Fine.", 23: "Fees", 41: "Good", 66: "Parking", 90: "Okay", 117: "Canteen", 140: "Stress", 163: "Nothing"}
for i, t in short.items():
    rows[i - 1][3] = t
    rows[i - 1][4] = random.choice([2, 3, 4])
# synthetic personal details (all invented) to demonstrate anonymisation
pii = {12: "Please call me on 98765 43210 about the bus timing, it is always late.",
       37: "My name is Priya Raman and the wifi in the lab never works. Mail me at priya.test@example.com.",
       58: "Ms. Lakshmi from the accounts section never replies, please fix the fee portal. Roll no 21CS104.",
       79: "Parent here (mob +91 90000 11111): the fees increase every year without notice.",
       101: "Dr. Kumar is an excellent teacher, very clear explanations. See www.example.org/feedback",
       126: "Staff ID: EMP4521 - workload is too heavy and the paperwork never ends."}
for i, t in pii.items():
    rows[i - 1][3] = t

df = pd.DataFrame(rows, columns=["response_id", "respondent_group", "question", "answer", "satisfaction"])
out = Path(__file__).resolve().parent.parent / "data" / "survey_responses.csv"
df.to_csv(out, index=False)
print(len(df), "rows ->", out)
print(df.respondent_group.value_counts().to_dict())
