# Prompt 01: <short title>

Task: Create an AI-based study planner that helps students organize their subjects, manage study time, and prepare for examinations

## Weak prompt (before)
```
Create a study timetable for students.
```

## Improved prompt (after)
```
ROLE:Act as an experienced AI education assistant and academic planner.
TASK:Create an AI-based student study planner that helps students prepare for examinations effectively.
CONTEXT:Students have multiple subjects, limited study time, assignments, and examination deadlines. They need a simple and effective study schedule.
INSTRUCTIONS / CONSTRAINTS:
1. Create a weekly study timetable.
2. Divide subjects according to their difficulty.
3. Include short breaks between study sessions.
4. Prioritize upcoming examinations.
5. Include revision time and practice tests.
6. Make the schedule realistic and easy to follow.
7. Avoid scheduling too many hours continuously.

FORMAT / AUDIENCE / TONE:
Present the timetable in a clear table format.
Use simple English suitable for college students.
Keep the explanation short, practical, and student-friendly.
```

## Scores (1 to 5)
| Tool | Version | Relevance | Format | Tone | Accuracy |
|------|---------|-----------|--------|------|----------|
| ChatGPT | before | 3 | 2 | 3 | 3 |
| ChatGPT | after | 5 | 5 | 5 | 5 |
| Gemini | before | 3 | 3 | 3 | 3 |
| Gemini | after | 5 | 5 | 4 | 5 |
| Claude | before | 3 | 3 | 4 | 3 |
| Claude | after | 5 | 5 | 5 | 5 |
| Copilot | before | 3 | 2 | 3 | 3 |
| Copilot | after | 5 | 4 | 4 | 4 |

## Failure observed
The original prompt was too short and did not provide enough information about student requirements. The generated timetable could lack proper breaks, revision sessions, and subject priorities.
## Change made
The prompt was improved by adding a specific role, task, context, instructions, constraints, output format, target audience, and tone.
## Result after change
Improved

The improved prompt produces a more structured, clear, practical, and student-friendly study plan.

## Honest conclusion
Prompt engineering helps improve the quality of AI-generated responses. A well-structured prompt provides clear instructions and context, helping AI tools generate more relevant and organized results. Actual performance should be verified by testing the prompts in each AI tool.
