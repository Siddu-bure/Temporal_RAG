# Custom Dataset Guide

How to use your own temporal documents with DyG-RAG.

## Quick Example

Create `my_events.json`:

```json
[
  {
    "title": "Company Founded",
    "context": "TechCorp was founded in January 2020 by Sarah Chen and Mike Johnson in San Francisco.",
    "doc_id": "event_001",
    "timestamp": "2020-01-15"
  },
  {
    "title": "Seed Funding",
    "context": "In March 2020, TechCorp raised $2M in seed funding from Acme Ventures.",
    "doc_id": "event_002",
    "timestamp": "2020-03-20"
  },
  {
    "title": "First Product Launch",
    "context": "The company launched its flagship product on June 1, 2020, gaining 5000 users in the first week.",
    "doc_id": "event_003",
    "timestamp": "2020-06-01"
  }
]
```

Then run:

```bash
python run.py
# Choose: 2 (Custom JSON file)
# Enter path: my_events.json
```

---

## JSON Format Specification

### Required Fields

```json
{
  "title": "Event name or document title",
  "context": "The main text describing the event with temporal info"
}
```

### Optional But Recommended

```json
{
  "doc_id": "unique_identifier",
  "timestamp": "2020-01-15"
}
```

### Alternative Field Names

The system accepts these alternative names:
- **content** instead of **context**
- **id** instead of **doc_id**
- **date** instead of **timestamp**

---

## Best Practices

### 1. Include Temporal Information

**Good:**
```json
{
  "context": "In March 2020, the company expanded to Europe."
}
```

**Better:**
```json
{
  "context": "In March 2020, the company expanded to Europe.",
  "timestamp": "2020-03"
}
```

### 2. Be Specific About Dates

Use natural language AND structured timestamps:
- "January 2020" + timestamp: "2020-01"
- "February 5, 1996" + timestamp: "1996-02-05"

### 3. One Event Per Document

Instead of:
```json
{
  "context": "Founded in 2020. Launched product in 2021. Went public in 2022."
}
```

Use:
```json
[
  {"context": "Founded in January 2020.", "timestamp": "2020-01"},
  {"context": "Launched product in March 2021.", "timestamp": "2021-03"},
  {"context": "Went public in September 2022.", "timestamp": "2022-09"}
]
```

### 4. Include Context

**Minimal:**
```json
{
  "context": "Pat Duncan became vice president."
}
```

**Better:**
```json
{
  "context": "In February 1996, Pat Duncan was promoted to vice president of operations at Acme Corp."
}
```

---

## Example Datasets

### Timeline of Company Events

```json
[
  {
    "title": "Founding",
    "context": "Acme Inc was founded in January 2019 by John Doe and Jane Smith.",
    "timestamp": "2019-01-01"
  },
  {
    "title": "Series A Funding",
    "context": "Raised $5M Series A from Venture Capital Partners in June 2019.",
    "timestamp": "2019-06-15"
  },
  {
    "title": "Product Launch",
    "context": "Launched version 1.0 of the flagship product in September 2019.",
    "timestamp": "2019-09-01"
  },
  {
    "title": "Expansion",
    "context": "Opened offices in New York and London in March 2020.",
    "timestamp": "2020-03-01"
  }
]
```

Good questions for this data:
- "When was Acme Inc founded?"
- "What happened after the Series A funding?"
- "Who founded the company?"
- "What events occurred in 2019?"

### Historical Events

```json
[
  {
    "title": "Declaration of Independence",
    "context": "On July 4, 1776, the Continental Congress adopted the Declaration of Independence.",
    "timestamp": "1776-07-04"
  },
  {
    "title": "Constitutional Convention",
    "context": "The Constitutional Convention began in May 1787 in Philadelphia.",
    "timestamp": "1787-05-25"
  }
]
```

### Personal Biography

```json
[
  {
    "title": "Education",
    "context": "Sarah graduated from MIT with a degree in Computer Science in June 2015.",
    "timestamp": "2015-06"
  },
  {
    "title": "First Job",
    "context": "Started as a software engineer at Google in August 2015.",
    "timestamp": "2015-08"
  },
  {
    "title": "Promotion",
    "context": "Promoted to senior engineer in January 2018.",
    "timestamp": "2018-01"
  }
]
```

---

## Timestamp Formats

### Recommended Formats

- **Year**: "2020"
- **Year-Month**: "2020-01" or "2020-01-01"
- **Full Date**: "2020-01-15"
- **Natural**: Works in text, e.g., "January 2020", "Feb 1996"

### What Works

✅ "2020-01-15"  
✅ "2020-01"  
✅ "2020"  
✅ "January 2020" (in context text)  
✅ "Feb 1996" (in context text)  

---

## File Size Guidelines

- **Small**: 10-50 documents - Fast (< 1 min)
- **Medium**: 50-200 documents - Moderate (2-5 min)
- **Large**: 200-1000 documents - Slow (10-30 min)
- **Very Large**: 1000+ - Consider batching

---

## Tips for Better Results

### 1. Structure Matters

Good temporal information helps:
- Include dates in natural language
- Add timestamp fields
- Be specific about sequences

### 2. Quality Over Quantity

10 well-written temporal documents > 100 vague documents

### 3. Test First

Start with 5-10 documents to test:
- Verify format is correct
- Check graph builds successfully
- Test a few queries
- Then scale up

### 4. Clear Events

Each document should describe a clear event:
- What happened
- When it happened
- Who was involved
- Where it occurred (if relevant)

---

## Common Issues

### "Failed to parse JSON"

Check your JSON is valid:
```bash
python -c "import json; json.load(open('my_data.json'))"
```

### "No events extracted"

- Add more temporal information to text
- Use clearer event descriptions
- Include dates and times explicitly

### "Graph building takes too long"

- Start with fewer documents
- Use simpler text
- Check internet connection (API calls)

---

## Example: Converting Text to JSON

### From Plain Text

```
Company founded in 2020
Raised funding in 2021
Launched product in 2022
```

### To Proper JSON

```json
[
  {
    "title": "Founding",
    "context": "The company was founded in January 2020.",
    "timestamp": "2020-01"
  },
  {
    "title": "Funding",
    "context": "Raised Series A funding in March 2021.",
    "timestamp": "2021-03"
  },
  {
    "title": "Product Launch",
    "context": "Launched first product in June 2022.",
    "timestamp": "2022-06"
  }
]
```

---

## Need Help?

1. **Format issues**: Check JSON validity
2. **Results not good**: Add more temporal details
3. **Errors**: See main README.md

---

**Ready to use your own data?** Create your JSON file and run `python run.py`! 🚀

