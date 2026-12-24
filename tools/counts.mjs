/* counts.mjs — the numbers in README.md, computed from the content registry.
   usage: node tools/counts.mjs            print the per-track table
          node tools/counts.mjs --write    rewrite the block between the counts markers in README.md
          node tools/counts.mjs --check    exit 1 if that block is out of date */
import { readFileSync, writeFileSync } from 'node:fs';
import { TRACKS, GLOSSARY, PATHS, CHALLENGES, allRefs } from '../js/content/index.js';
import { VIZ_IDS } from '../js/viz/index.js';

const count = (lessons, t) => lessons.reduce((a, l) => a + l.sections.filter((s) => s.t === t).length, 0);
const cells = (lessons) => [
  lessons.length,
  count(lessons, 'viz'),
  count(lessons, 'diagram'),
  lessons.filter((l) => CHALLENGES[l.id]).length,
  count(lessons, 'code'),
  count(lessons, 'quiz'),
];

const all = TRACKS.flatMap((t) => t.lessons);
const placed = new Set(all.flatMap((l) => l.sections.filter((s) => s.t === 'viz').map((s) => s.id)));
const row = (xs) => `| ${xs.join(' | ')} |`;

const block = [
  row(['Track', 'Lessons', 'Figures', 'Diagrams', 'Challenges', 'Code blocks', 'Quizzes']),
  row(['---', ...Array(6).fill('--:')]),
  ...TRACKS.map((t) => row([`${t.num}. ${t.name}`, ...cells(t.lessons)])),
  row(['**Total**', ...cells(all).map((n) => `**${n}**`)]),
  '',
  `Figures are counted by placement: ${placed.size} distinct interactive figures (of ${VIZ_IDS.length} built) appear in ` +
  `${count(all, 'viz')} places. There are also ${count(all, 'deriv')} collapsible derivations, ` +
  `${allRefs().length} cited sources, ${GLOSSARY.length} glossary terms and ${PATHS.length} learning paths.`,
].join('\n');

const readme = new URL('../README.md', import.meta.url);
const marked = /(<!-- counts:start[^>]*-->\n)[\s\S]*?(\n<!-- counts:end -->)/;
const mode = process.argv[2];

if (mode === '--write' || mode === '--check') {
  const src = readFileSync(readme, 'utf8');
  if (!marked.test(src)) { console.error('README.md has no counts markers'); process.exit(1); }
  const next = src.replace(marked, (_, a, b) => a + block + b);
  if (mode === '--write') { writeFileSync(readme, next); console.log('README.md counts written.'); }
  else if (next !== src) { console.error('README.md counts are stale: run node tools/counts.mjs --write'); process.exit(1); }
  else console.log('README.md counts are current.');
} else console.log(block);
