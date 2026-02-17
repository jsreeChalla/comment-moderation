import dotenv from "dotenv";
dotenv.config();

export const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
export const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
// Set to "gemini" for free tier, "openai" for OpenAI (default: gemini if key present)
export const MODERATION_PROVIDER =
  process.env.MODERATION_PROVIDER || (process.env.GEMINI_API_KEY ? "gemini" : "openai");
