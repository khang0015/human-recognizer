import { sql } from "drizzle-orm";
import { pgTable, text, varchar } from "drizzle-orm/pg-core";
import { createInsertSchema } from "drizzle-zod";
import { z } from "zod";

export const users = pgTable("users", {
  id: varchar("id").primaryKey().default(sql`gen_random_uuid()`),
  username: text("username").notNull().unique(),
  password: text("password").notNull(),
});

export const insertUserSchema = createInsertSchema(users).pick({
  username: true,
  password: true,
});

export type InsertUser = z.infer<typeof insertUserSchema>;
export type User = typeof users.$inferSelect;

// Human Action Recognition API Types - Updated for multi-model predictions
export interface ModelPrediction {
  class: string;
  confidence: number;
  class_index: number;
}

export interface ModelError {
  error: string;
}

export interface PredictionResponse {
  predictions: {
    efficientnet: ModelPrediction | ModelError;
    regnet: ModelPrediction | ModelError;
    convnextv2: ModelPrediction | ModelError;
  };
  image: string; // Base64 encoded original image
}

export interface ApiError {
  error: string;
  message?: string;
}