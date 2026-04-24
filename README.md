# 08 — Multi-Agent Pipeline (Researcher + Writer + Human Feedback)

A **multi-agent workflow** where specialized agents collaborate: one researches, one writes, one formats — and a human can reject the output and trigger a re-research cycle.

## 🔍 What It Does

1. **Researcher agent** searches the web using Tavily
2. **Writer agent** transforms research into clean prose
3. **Format agent** polishes the final output
4. **Human** reviews and decides: satisfied or wants re-research?
5. If unsatisfied → loops back to research with same query

## 🧠 Concepts Demonstrated

- Multi-agent specialization (researcher, writer, formatter)
- Tool binding per agent (`llm.bind_tools([tool])`)
- Human feedback loop with conditional re-routing
- `SystemMessage` + `HumanMessage` composition per node
- Graph cycles — a node pointing back to an earlier node

## 🚀 How to Run

```bash
cd 08-multi-modal-agent
python multimod.py
```

**Interactive session:**

```
Is this helpful just answer in (yes/no): no
[Agent re-researches and generates a new answer]

Is this helpful just answer in (yes/no): yes
[Final answer printed]
```

## 📊 Graph Flow

```
START
  │
  ▼
research         ← Tavily web search
  │
  ▼
writer           ← Formats research into readable content
  │
  ▼
format/answer    ← Final polish
  │
  ▼
human            ← ⏸ Human: yes/no
  │
  ├── "yes" ──► END
  └── "no"  ──► research  (retry loop)
```

## 🛠️ Agents / Nodes

| Node | Role | Tool |
|------|------|------|
| `research` | Web research | `TavilySearchResults` |
| `writer` | Content writing | `writer_tool` (LLM) |
| `format` | Output formatting | Direct LLM |
| `human` | Human feedback | `input()` |

## 📂 Files

| File | Description |
|------|-------------|
| `multimod.py` | Multi-agent research + write + feedback pipeline |

## ⚙️ Requirements

- `GROQ_API_KEY` in `.env`
- `TAVILY_API_KEY` in `.env`

## 💡 Extension Ideas

- Replace `input()` with a web UI (Streamlit / Gradio) for richer feedback
- Add a "feedback" field where humans specify *what* to improve
- Add a maximum retry counter to prevent infinite loops
- Log each research cycle for comparison
