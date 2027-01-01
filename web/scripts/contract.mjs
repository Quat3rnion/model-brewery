// Writes the files that repeat api/openapi.json: the web types and the kind
// tables of the documents. `--check` changes nothing and fails when one of
// them is not current.
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const root = new URL('../../', import.meta.url);
const document = JSON.parse(readFileSync(new URL('api/openapi.json', root), 'utf8'));
const schemas = document.components.schemas;

const literal = (value) => JSON.stringify(value);
const key = (name) => (/^[A-Za-z_$][\w$]*$/.test(name) ? name : literal(name));
const union = (types) => {
  const unique = [...new Set(types)];
  return unique.includes('unknown') ? 'unknown' : unique.join(' | ') || 'never';
};
const group = (type) => (/[|&]/.test(type) ? `(${type})` : type);
// A branch that only adds constraints gives a type nothing.
const shapes = (schema) =>
  ['$ref', 'type', 'const', 'enum', 'properties', 'oneOf', 'anyOf', 'allOf'].some(
    (word) => word in schema,
  );

function object(schema) {
  const required = new Set(schema.required);
  const fields = Object.entries(schema.properties ?? {}).map(
    ([name, value]) => `${key(name)}${required.has(name) ? '' : '?'}: ${type(value)}`,
  );
  const extra = schema.additionalProperties;
  if (!fields.length) {
    return `Record<string, ${typeof extra === 'object' ? type(extra) : extra === false ? 'never' : 'unknown'}>`;
  }
  return `{ ${fields.join('; ')} }`;
}

function type(schema) {
  if (schema === true || !shapes(schema)) return 'unknown';
  if (schema === false) return 'never';
  if (schema.$ref) return schema.$ref.split('/').at(-1);
  if ('const' in schema) return literal(schema.const);
  if (schema.enum) return union(schema.enum.map(literal));
  const parts = [];
  const names = [schema.type].flat().filter(Boolean);
  if (names.length || schema.properties) {
    const own = (name) => {
      if (name === 'object') return object(schema);
      if (name === 'array') return `${group(type(schema.items ?? true))}[]`;
      return (
        { string: 'string', integer: 'number', number: 'number', boolean: 'boolean', null: 'null' }[
          name
        ] ?? 'unknown'
      );
    };
    parts.push(union((names.length ? names : ['object']).map(own)));
  }
  for (const word of ['oneOf', 'anyOf']) {
    const branches = (schema[word] ?? []).filter(shapes);
    // Beside own properties, branches only narrow them.
    if (branches.length && !schema.properties) parts.push(union(branches.map(type)));
  }
  for (const part of (schema.allOf ?? []).filter(shapes)) {
    if (!part.if) parts.push(type(part));
  }
  return parts.length === 1 ? parts[0] : parts.map(group).join(' & ') || 'unknown';
}

export function types() {
  const lines = Object.entries(schemas).map(
    ([name, schema]) => `export type ${name} = ${type(schema)};`,
  );
  return `// Generated from api/openapi.json by web/scripts/contract.mjs. Do not edit.\n${lines.join('\n')}\n`;
}

const code = (values) => values.map((value) => `\`${value}\``).join(', ');
const table = (head, rows) =>
  [head, head.map(() => '---'), ...rows].map((row) => `| ${row.join(' | ')} |`).join('\n');
const resolve = (schema) => (schema.$ref ? schemas[schema.$ref.split('/').at(-1)] : schema);
const property = (schema, name) =>
  resolve(schema).properties?.[name] ??
  (resolve(schema).allOf ?? []).map((part) => property(part, name)).find(Boolean);

export function tables() {
  const variants = new Map(
    schemas.NewJob.oneOf.map((variant) => [property(variant, 'kind').const, variant]),
  );
  const internal = schemas.Job.properties.kind.anyOf.find((branch) => branch.enum).enum;
  const jobs = schemas.JobKind.enum.map((kind) => {
    const variant = variants.get(kind);
    if (!variant) return [`\`${kind}\``, 'Not through `createJob`; it has its own route.'];
    const options = property(variant, 'options').$ref?.split('/').at(-1);
    return [`\`${kind}\``, options ? `\`${options}\`` : 'see `NewJob`'];
  });
  const events = schemas.ChangeEvent.properties.kind.enum;
  return [
    'Job kinds that you can submit (`JobKind`):',
    table(['Kind', 'Options schema'], jobs),
    `Job kinds that only the controller makes: ${code(internal)}.`,
    `Model and input kinds (\`ModelKind\`): ${code(schemas.ModelKind.enum)}.`,
    `Change feed kinds (\`ChangeEvent\`): ${code(events)}.`,
  ].join('\n\n');
}

export function withTables(text, path) {
  const [start, end] = ['<!-- contract:kinds -->', '<!-- /contract:kinds -->'];
  const from = text.indexOf(start);
  const to = text.indexOf(end);
  if (from < 0 || to < from) throw new Error(`${path}: no ${start} block`);
  return `${text.slice(0, from + start.length)}\n${tables()}\n${text.slice(to)}`;
}

/** Each generated file with its present and its wanted text. */
export function outputs() {
  const read = (path) => {
    try {
      return readFileSync(new URL(path, root), 'utf8');
    } catch {
      return '';
    }
  };
  const documents = ['OPERATOR.md', '.opencode/skills/brewery-agent-operator/SKILL.md'];
  return [
    ['web/src/lib/contract.gen.ts', types()],
    ...documents.map((path) => [path, withTables(read(path), path)]),
  ].map(([path, wanted]) => ({ path, present: read(path), wanted }));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const stale = outputs().filter((file) => file.present !== file.wanted);
  if (process.argv.includes('--check')) {
    for (const file of stale)
      console.error(`${file.path} is not current. Run: npm run contract (in web/)`);
    process.exit(stale.length ? 1 : 0);
  }
  for (const file of stale) writeFileSync(fileURLToPath(new URL(file.path, root)), file.wanted);
}
