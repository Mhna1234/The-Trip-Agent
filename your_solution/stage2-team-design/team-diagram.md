# דיאגרמת הצוות

הסוכנים לא מדברים זה עם זה: כל ההודעות עוברות דרך `travel_agent`. הכלים הדטרמיניסטיים הם תשתית ולא סוכנים.

## מבנה הצוות

```mermaid
flowchart TD
    S["תרחיש (קלט)"] --> TA
    TA(["travel_agent<br/>סוכן הנסיעות"])
    TA <-->|"1. חלוקה מומלצת ובדיקת עלות"| B["budget<br/>סוכן תקציב"]
    TA <-->|"2. יעד, טיסות, מלון, חדרים"| L["logistics<br/>סוכן לוגיסטיקה"]
    TA <-->|"3. מסלול יומי"| I["itinerary<br/>סוכן מסלול"]
    B & L & I -.-> T["כלים דטרמיניסטיים (לא סוכנים):<br/>מחשבון עלויות, שעות פתיחה, דרכון, מדרגות"]
    TA --> G["בדיקה דטרמיניסטית סופית<br/>(הבודק הרשמי validate.py)"]
    G -->|עבר| F["trip_plan: feasible"]
    G -->|"נפסל: תיקון, עד 3 סבבים"| TA
    TA -->|"הוכח שאי אפשר"| H["trip_plan: infeasible<br/>חלופות + question_for_human"]
    H -.-> N["נועה מחליטה"]
```

## מי רשאי לפסול את מי

כל פסילה עוברת דרך `travel_agent`, שמחזיר את ההצעה לתיקון אצל מי שאחראי עליה.

```mermaid
flowchart LR
    B["budget"] -- "פוסל: חריגת תקציב" --> L["logistics"]
    B -- "פוסל: חריגת תקציב" --> I["itinerary"]
    L -- "פוסל: פעילות מחוץ לחלון הגעה או יציאה" --> I
    I -- "פוסל: מלון מעל max_steps" --> L
```

כל החיצים עוברים בפועל דרך `travel_agent`, והוא גם בודק סופית כל תוכנית לפני שהיא יוצאת.

## דוגמה להמחשה בלבד: מסלול של פסילה ותיקון

זו המחשה של הזרימה, לא תוצאה של הרצה אמיתית.

```mermaid
sequenceDiagram
    participant TA as travel_agent
    participant L as logistics
    participant B as budget
    participant I as itinerary
    TA->>L: בקשת הצעה (סבב 1)
    L-->>TA: propose: יעד, תחבורה, מלון
    TA->>B: בדיקת עלות ההצעה
    B-->>TA: approve
    TA->>I: בקשת מסלול על בסיס ההצעה
    I-->>TA: propose: מסלול יומי
    TA->>B: בדיקת עלות הפעילויות
    B-->>TA: veto: חריגה מתקרה אישית
    TA->>I: revise: להחליף פעילות יקרה (סבב 2)
    I-->>TA: revise: מסלול מתוקן
    TA->>B: בדיקה חוזרת
    B-->>TA: approve
    TA->>TA: בדיקה סופית עברה, approve
```
