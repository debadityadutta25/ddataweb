import express from "express";
import path from "path";
import dotenv from "dotenv";
import { GoogleGenAI, Type } from "@google/genai";
import { createServer as createViteServer } from "vite";

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json({ limit: "50mb" }));

// Lazy initializer for Gemini client
let genAiInstance: GoogleGenAI | null = null;
function getGenAI(): GoogleGenAI {
  if (!genAiInstance) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      console.warn("GEMINI_API_KEY environment variable is not defined.");
    }
    genAiInstance = new GoogleGenAI({
      apiKey: apiKey || "",
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return genAiInstance;
}

// Health check endpoint
app.get("/api/health", (_req, res) => {
  res.json({ status: "ok", timestamp: new Date().toISOString() });
});

// AI Overview & Description Generator
app.post("/api/gemini/overview", async (req, res) => {
  try {
    const { fileName, rowCount, columnCount, columns, sampleData, summaryStats } = req.body;

    const ai = getGenAI();
    const prompt = `You are DData, an elite AI Data Science Agent.
Analyze the following dataset metadata and produce a rich, highly insightful executive summary.

Dataset Info:
- File Name: ${fileName}
- Dimensions: ${rowCount} rows x ${columnCount} columns
- Column Names: ${JSON.stringify(columns)}
- Column Summary Stats: ${JSON.stringify(summaryStats, null, 2)}
- First 5 Rows Sample: ${JSON.stringify(sampleData, null, 2)}

Please return a detailed JSON object with the following fields:
1. "overview": A concise 2-3 paragraph executive summary of what this dataset appears to represent, key themes, quality highlights, and potential use cases.
2. "dataStory": A compelling narrative describing key patterns, potential relationships between variables, and notable characteristics.
3. "qualityInsights": Array of 3-5 data quality observations or observations (e.g. missing values, skewness, outliers, formatting consistency).
4. "recommendedQueries": Array of 5 natural language questions specific to this dataset that the user should ask DData to gain actionable insights.
`;

    const response = await ai.models.generateContent({
      model: "gemini-3.6-flash",
      contents: prompt,
      config: {
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            overview: { type: Type.STRING },
            dataStory: { type: Type.STRING },
            qualityInsights: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
            recommendedQueries: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
          },
          required: ["overview", "dataStory", "qualityInsights", "recommendedQueries"],
        },
      },
    });

    const text = response.text || "{}";
    res.json(JSON.parse(text));
  } catch (err: any) {
    console.error("Error generating AI overview:", err);
    res.status(500).json({
      error: "Failed to generate AI overview.",
      details: err.message || String(err),
    });
  }
});

// Smart AI Data Type Inference
app.post("/api/gemini/smart-types", async (req, res) => {
  try {
    const { columns, samplesByColumn } = req.body;

    const ai = getGenAI();
    const prompt = `You are DData, an AI Data Engineer. Automatically analyze column samples and identify the most accurate semantic data types.
Available semantic data types:
- "Numeric (Integer)"
- "Numeric (Float)"
- "Categorical"
- "Boolean"
- "DateTime"
- "Currency"
- "Email"
- "URL / Link"
- "ID / Key"
- "Text / NLP"
- "Geographic (Location)"

For each column, provide:
- "detectedType": one of the exact strings above
- "confidence": integer 1-100
- "reason": brief 1-sentence technical explanation
- "formattingTip": optional tip if cleanup is recommended (e.g. strip '$' or parse ISO date)

Data samples per column:
${JSON.stringify(samplesByColumn, null, 2)}
`;

    const response = await ai.models.generateContent({
      model: "gemini-3.6-flash",
      contents: prompt,
      config: {
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            typeInferences: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  column: { type: Type.STRING },
                  detectedType: { type: Type.STRING },
                  confidence: { type: Type.INTEGER },
                  reason: { type: Type.STRING },
                  formattingTip: { type: Type.STRING },
                },
                required: ["column", "detectedType", "confidence", "reason"],
              },
            },
          },
          required: ["typeInferences"],
        },
      },
    });

    const text = response.text || '{"typeInferences":[]}';
    res.json(JSON.parse(text));
  } catch (err: any) {
    console.error("Error in AI smart data types:", err);
    res.status(500).json({
      error: "Failed to infer smart data types.",
      details: err.message || String(err),
    });
  }
});

// Natural Language Q&A Data Query Agent Endpoint
app.post("/api/gemini/query", async (req, res) => {
  try {
    const { question, datasetMeta, computedContext } = req.body;

    const ai = getGenAI();
    const prompt = `You are DData, an intelligent AI Data Query Agent.
Answer the user's question based on the dataset summary and pre-computed execution results.

User Question: "${question}"

Dataset Schema & Columns:
${JSON.stringify(datasetMeta.columns, null, 2)}

Pre-computed Aggregations / Exact Statistical Context from Client:
${JSON.stringify(computedContext, null, 2)}

Instructions:
1. Provide a direct, highly accurate analytical response with detailed findings.
2. Provide a Python / Pandas or JavaScript equivalent snippet showing how this query is computed.
3. If applicable, recommend visualization settings (chartType: 'bar' | 'line' | 'pie' | 'scatter' | 'area', xAxisKey, yAxisKeys, and structured chartData array extracted from computedContext).
4. Highlight 2-4 key metric callouts.

Return JSON according to the schema.
`;

    const response = await ai.models.generateContent({
      model: "gemini-3.6-flash",
      contents: prompt,
      config: {
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            answerText: { type: Type.STRING },
            codeSnippet: { type: Type.STRING },
            keyMetrics: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  label: { type: Type.STRING },
                  value: { type: Type.STRING },
                  change: { type: Type.STRING },
                },
                required: ["label", "value"],
              },
            },
            chartConfig: {
              type: Type.OBJECT,
              properties: {
                chartType: { type: Type.STRING, description: "bar, line, pie, scatter, area" },
                title: { type: Type.STRING },
                xAxisKey: { type: Type.STRING },
                yAxisKeys: {
                  type: Type.ARRAY,
                  items: { type: Type.STRING },
                },
                chartData: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      name: { type: Type.STRING },
                      value: { type: Type.NUMBER },
                      category: { type: Type.STRING },
                      value2: { type: Type.NUMBER },
                    },
                  },
                },
              },
            },
          },
          required: ["answerText", "codeSnippet", "keyMetrics"],
        },
      },
    });

    const text = response.text || "{}";
    res.json(JSON.parse(text));
  } catch (err: any) {
    console.error("Error in AI query agent:", err);
    res.status(500).json({
      error: "Failed to answer query.",
      details: err.message || String(err),
    });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`DData server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
