import type { PhotoAnswer } from "./deck";

// Each port carries one request. Disconnecting it cancels that request.
export const recognitionPort = "deck-engine";
export type Command = { type: "read"; url: string };
export type Answer = PhotoAnswer;

// The host multiplexes the ports over one worker.
export type Job = { id: number; command: Command | { type: "cancel" } };
export type Reply = { id: number; answer: Answer };
