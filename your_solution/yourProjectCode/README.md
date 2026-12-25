# איך מריצים

דרישות: Python 3.11 ומפתח OpenAI. כל הפקודות מתוך `your_solution/yourProjectCode/`.

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env                      # ממלאים OPENAI_API_KEY (ואפשר OPENAI_MODEL, ברירת מחדל gpt-4.1)
python -m trip_team.run_all               # מריץ את הצוות על s1..s4 וכותב את 8 הקבצים ל-your_solution/outputs/
python -m pytest                          # בדיקות (בלי מפתח ובלי קריאות למודל)
python ../../instructions_and_data/selfValidationTool/validate.py   # הבודק הרשמי (ב-Windows קודם PYTHONUTF8=1)
```

אפשר גם תרחיש אחד: `python -m trip_team.run_all s2`. כל סוכן רץ גם לבד (שלב 3): `python -m trip_team.agents.budget s2` (וכך `logistics`, `itinerary`). הסוכן היחיד משלב 1: `python -m trip_team.single_agent s2 s3`.

# מבנה הקוד

| קובץ | תפקיד |
|---|---|
| `trip_team/graph.py` | סוכן הנסיעות: גרף LangGraph אחד עם המצב, הצמתים, הניתוב, מגבלת הסבבים והיומן |
| `trip_team/agents/{budget,logistics,itinerary}.py` | שלושת המתמחים: הכנת הקשר, קריאה אחת למודל, וביקורת דטרמיניסטית (וטו). הפרומפטים ב-`agents/prompts/` |
| `trip_team/core/feasibility.py`, `tools.py` | חישובים דטרמיניסטיים: עלויות, דרכון, שעות, היתכנות והחלופות |
| `trip_team/core/review.py`, `protocol.py` | וטו מובנה (`ConstraintViolation`) והרכבת התוכנית. עטיפה של הבודק הרשמי ב-`oracle.py` |
| `trip_team/llm.py` | LangChain: `ChatOpenAI.with_structured_output` |
| `trip_team/run_all.py` | מריץ ומייצא רק תוצאות שעברו את הבודק והסכמה הרשמיים |
