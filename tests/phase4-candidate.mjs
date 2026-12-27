import fs from 'node:fs';
export async function candidate(page, CANDIDATE = process.env.CANDIDATE) {
  if (CANDIDATE) {
    await page.route('**/static/*', async (r) => {
      const f = CANDIDATE + '/' + new URL(r.request().url()).pathname.split('/').pop();
      if (fs.existsSync(f)) return r.fulfill({ path: f });
      await r.continue();
    });
  }
}
