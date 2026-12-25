# The Trip Quest: צוות סוכנים לתכנון טיול קבוצתי

**מה בניתי:** צוות של ארבעה סוכנים שמתכנן טיול לחמישה מטיילים על חבילת הנתונים שסופקה: סוכן נסיעות (מתאם, גרף LangGraph) ושלושה מתמחים, `budget`, `logistics` ו-`itinerary`. המתמחים מציעים ופוסלים, כל ההודעות עוברות דרך סוכן הנסיעות (עד 3 סבבים) ונרשמות ביומן אמיתי, ואם אין תוכנית חוקית הוא מגיש חלופות ושואל את נועה. הכסף, הדרכונים, השעות והמזהים נבדקים בקוד ובבודק הרשמי, לא על ידי המודל.

**כלים ומודל:** Python 3.11, LangGraph, LangChain (`langchain-openai`), Pydantic, OpenAI `gpt-4.1`.

**איך מריצים** (מתוך `your_solution/yourProjectCode/`, פירוט ב-README שם):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env   # ממלאים OPENAI_API_KEY
python -m trip_team.run_all && python ../../instructions_and_data/selfValidationTool/validate.py
# ב-Windows להגדיר קודם PYTHONUTF8=1 (PowerShell: $env:PYTHONUTF8=1) כדי שהבודק יציג עברית
```

**מה איפה:** `your_solution/stage1-single-agent` (סוכן יחיד ויומן כשלים), `stage2-team-design` (תפקידים ותרשים), `stage3-agents` (סוכן בכל תיקייה עם קלט ופלט אמיתיים), `stage4-travel-agent` (סוכן הנסיעות, זרימה וכללים), `outputs` (שמונת הקבצים), `yourProjectCode` (הקוד והבדיקות).
