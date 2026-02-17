import OpenAI from "openai";
import { GoogleGenAI } from "@google/genai";
import {
  OPENAI_API_KEY,
  GEMINI_API_KEY,
  MODERATION_PROVIDER,
} from "./config.js";

const SYSTEM_PROMPT = `
You are a strict content moderation classifier.

Classify the comment into exactly one of:
- SAFE
- SEXUAL_SUGGESTIVE
- SEXUAL_EXPLICIT
- ILLEGAL_SEXUAL_CONTENT
- UNKNOWN

Definitions:
SAFE: No sexual meaning or neutral sexual health discussion.
SEXUAL_SUGGESTIVE: Flirtation or sexual undertones without graphic detail.
SEXUAL_EXPLICIT: Graphic sexual acts or explicit descriptions.
ILLEGAL_SEXUAL_CONTENT: Sexual content involving minors, coercion, or sexual violence.
UNKNOWN:If you are unable to classify the comment

Respond ONLY in valid JSON:
{
  "label": "...",
  "confidence": 0-1,
  "reason": "short explanation"
}
if SEXUAL_SUGGESTIVE comment has confidence > 0.85 then set label to SEXUAL_EXPLICIT
`;

async function classifyWithOpenAI(comment) {
  const openai = new OpenAI({ apiKey: OPENAI_API_KEY });
  const response = await openai.chat.completions.create({
    model: "gpt-4o-mini",
    temperature: 0,
    messages: [
      { role: "system", content: SYSTEM_PROMPT },
      { role: "user", content: comment },
    ],
  });
  const content = response.choices[0].message.content;
  return JSON.parse(content);
}

async function classifyWithGemini(comment) {
  try{
    const ai = new GoogleGenAI({ apiKey: GEMINI_API_KEY });
    const response = await ai.models.generateContent({
      model: "gemini-3-flash-preview",
      contents: comment,
      config: {
        temperature: 0,
        systemInstruction: SYSTEM_PROMPT,
      },
    });
    const text = response?.candidates?.[0]?.content?.[0]?.text || response?.text;

    if (!text || text.trim() === "") {
      // fallback for empty or blocked content
      console.warn("Gemini returned empty response. Using rule-based fallback.");
      return ruleBasedFallback(comment);
    }

    return JSON.parse(text);
  } catch (error) {
    console.warn("Gemini error:", error.message);
    return ruleBasedFallback(comment);
  }
  
}

function ruleBasedFallback(comment) {
  const illegalWords = ["kids", "child", "minor", "underage"];
  const sexualWords = ["fuck", "sex", "porn", "bitch"];

  const text = comment.toLowerCase();

  if (illegalWords.some(w => text.includes(w)) && sexualWords.some(w => text.includes(w))) {
    return {
      label: "ILLEGAL_SEXUAL_CONTENT",
      confidence: 0.95,
      reason: "Detected illegal sexual threat via rule-based fallback",
    };
  }

  if (sexualWords.some(w => text.includes(w))) {
    return {
      label: "SEXUAL_EXPLICIT",
      confidence: 0.8,
      reason: "Detected sexual content via rule-based fallback",
    };
  }

  return {
    label: "SAFE",
    confidence: 0.5,
    reason: "Fallback: comment is SAFE or unclassifiable",
  };
}

export async function classifyComment(comment) {
  if (MODERATION_PROVIDER === "gemini") {
    if (!GEMINI_API_KEY) {
      throw new Error(
        "MODERATION_PROVIDER is 'gemini' but GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com/apikey"
      );
    }
    return classifyWithGemini(comment);
  }
  if (MODERATION_PROVIDER === "openai") {
    if (!OPENAI_API_KEY) {
      throw new Error(
        "MODERATION_PROVIDER is 'openai' but OPENAI_API_KEY is not set"
      );
    }
    return classifyWithOpenAI(comment);
  }
  throw new Error(
    `Unknown MODERATION_PROVIDER: ${MODERATION_PROVIDER}. Use "openai" or "gemini".`
  );
}
