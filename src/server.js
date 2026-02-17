import express from "express";
import { classifyComment } from "./moderation_service.js";

const app = express();
app.use(express.json());

app.post("/moderate", async (req, res) => {
  try {
    const { comment } = req.body;

    if (!comment) {
      return res.status(400).json({ error: "Comment is required" });
    }

    const result = await classifyComment(comment);

    const flagged =
      result.label === "SEXUAL_EXPLICIT" ||
      result.label === "ILLEGAL_SEXUAL_CONTENT";

    res.json({
      ...result,
      flagged,
    });
  } catch (error) {
    console.error(error);
    res.status(500).json({ error: "Moderation failed" });
  }
});

app.listen(3000, () => {
  console.log("Moderation agent running on port 3000");
});
