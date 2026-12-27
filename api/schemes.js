import { handleRequest } from "../request-handler.js";

export default function schemes(req, res) {
  return handleRequest(req, res, true);
}
