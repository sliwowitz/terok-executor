// SPDX-FileCopyrightText: 2026 Jiri Vyskocil
//
// SPDX-License-Identifier: Apache-2.0
// terok:container — this file is deployed into task containers, not used on the host.

import { writeFile } from "node:fs/promises";

// Capture the root session actually prompted in this task, never another
// task's most recent session from the shared database, or a child agent.
export default {
  id: "terok.session",
  async setup({ session }) {
    const file = process.env.TEROK_SESSION_FILE;
    if (!file) return;
    await session.hook("prompt", async ({ sessionID }) => {
      try {
        const info = await session.get({ sessionID });
        if (!info.parentID) await writeFile(file, sessionID + "\n");
      } catch {
        console.error("terok: could not record the OpenCode session for automatic resume");
      }
    });
  },
};
