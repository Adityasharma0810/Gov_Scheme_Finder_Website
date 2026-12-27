import http from "node:http";
import { start } from "./local-patram.js";
import { handleRequest } from "./request-handler.js";

const port = Number(process.env.PORT || 3101);
const hosted = process.env.RENDER === "true";
export const server = http
  .createServer(handleRequest)
  .listen(port, hosted ? "0.0.0.0" : "127.0.0.1", () => {
    console.log(
      hosted
        ? "Listening on port " + server.address().port
        : "http://127.0.0.1:" + port,
    );
    start();
  });
