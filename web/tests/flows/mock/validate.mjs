// Checks each mock reply against api/openapi.json, so that the browser tests
// cannot pass with shapes that the controller never sends. It covers the JSON
// Schema keywords that the document uses.
import { readFileSync } from 'node:fs';

const document = JSON.parse(
  readFileSync(new URL('../../../../api/openapi.json', import.meta.url), 'utf8'),
);
/** Records with each field named: an unknown key is not on the wire. */
const COMPLETE = new Set(['Job', 'JobDetail', 'Conversion']);

const resolve = (schema) =>
  schema?.$ref
    ? schema.$ref
        .slice(2)
        .split('/')
        .reduce((node, part) => node[part], document)
    : schema;

const kind = (value) =>
  value === null
    ? 'null'
    : Array.isArray(value)
      ? 'array'
      : Number.isInteger(value)
        ? 'integer'
        : typeof value;
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const isObject = (value) => kind(value) === 'object';

/** Errors of `value`. `seen` collects the object keys that some schema names. */
export function errors(schema, value, at = '', seen = new Set()) {
  if (schema === true || schema === undefined) return [];
  if (schema === false) return [`${at}: not allowed`];
  const out = [];
  const fail = (text) => out.push(`${at || '/'}: ${text}`);
  const inner = (sub, item, place) => out.push(...errors(sub, item, place));
  const here = (sub) => out.push(...errors(sub, value, at, seen));
  if (schema.$ref) here(resolve(schema));
  if (schema.type) {
    const types = [schema.type].flat();
    const actual = kind(value);
    if (!types.includes(actual) && !(actual === 'integer' && types.includes('number')))
      fail(`must be ${types}`);
  }
  if (schema.enum && !schema.enum.some((item) => same(item, value)))
    fail(`not one of the values: ${JSON.stringify(value)}`);
  if ('const' in schema && !same(schema.const, value))
    fail(`must be ${JSON.stringify(schema.const)}`);
  if (typeof value === 'string') {
    if (schema.pattern && !new RegExp(schema.pattern, 'u').test(value))
      fail(`does not match ${schema.pattern}`);
    if (value.length < schema.minLength || [...value].length > schema.maxLength)
      fail('wrong length');
  }
  if (typeof value === 'number') {
    if (
      value < schema.minimum ||
      value > schema.maximum ||
      value <= schema.exclusiveMinimum ||
      value >= schema.exclusiveMaximum
    )
      fail(`out of range: ${value}`);
  }
  if (Array.isArray(value)) {
    if (value.length < schema.minItems || value.length > schema.maxItems)
      fail('wrong number of items');
    if (
      schema.uniqueItems &&
      new Set(value.map((item) => JSON.stringify(item))).size !== value.length
    )
      fail('items repeat');
    const prefix = schema.prefixItems ?? [];
    value.forEach((item, i) =>
      inner(i < prefix.length ? prefix[i] : schema.items, item, `${at}/${i}`),
    );
    if (schema.contains && !value.some((item) => !errors(schema.contains, item).length))
      fail('no item that it must contain');
  }
  if (isObject(value)) {
    const keys = Object.keys(value);
    for (const name of schema.required ?? []) if (!(name in value)) fail(`missing ${name}`);
    for (const [name, needs] of Object.entries(schema.dependentRequired ?? {})) {
      if (name in value)
        for (const other of needs) if (!(other in value)) fail(`${name} needs ${other}`);
    }
    if (keys.length < schema.minProperties || keys.length > schema.maxProperties)
      fail('wrong number of fields');
    for (const key of keys) {
      if (schema.propertyNames) inner(schema.propertyNames, key, `${at}/${key} (name)`);
      if (schema.properties && key in schema.properties) {
        seen.add(key);
        inner(schema.properties[key], value[key], `${at}/${key}`);
      } else if ('additionalProperties' in schema) {
        seen.add(key);
        if (schema.additionalProperties === false) fail(`unknown field ${key}`);
        else inner(schema.additionalProperties, value[key], `${at}/${key}`);
      }
    }
  }
  for (const sub of schema.allOf ?? []) here(sub);
  for (const word of ['anyOf', 'oneOf']) {
    if (!schema[word]) continue;
    const results = schema[word].map((sub) => {
      const names = new Set();
      return { found: errors(sub, value, at, names), names };
    });
    const passed = results.filter((result) => !result.found.length);
    if (!passed.length) {
      fail(
        `no ${word} branch; nearest: ${results
          .map((r) => r.found)
          .sort((a, b) => a.length - b.length)[0]
          .slice(0, 3)
          .join(' | ')}`,
      );
    } else if (word === 'oneOf' && passed.length > 1) fail('more than one oneOf branch');
    for (const result of passed) for (const name of result.names) seen.add(name);
  }
  if (schema.not && !errors(schema.not, value).length) fail('matches a schema that it must not');
  if (schema.if) {
    const names = new Set();
    const branch = errors(schema.if, value, at, names).length ? schema.else : schema.then;
    if (branch !== undefined) here(branch);
  }
  if (schema.unevaluatedProperties === false && isObject(value)) {
    for (const key of Object.keys(value)) if (!seen.has(key)) fail(`unknown field ${key}`);
  }
  return out;
}

function template(path) {
  const parts = path.split('/');
  return Object.keys(document.paths)
    .filter((name) => {
      const names = name.split('/');
      return (
        names.length === parts.length &&
        names.every((part, i) => (part.startsWith('{') ? parts[i] : part === parts[i]))
      );
    })
    .sort((a, b) => a.split('{').length - b.split('{').length)[0];
}

function complete(schema, value) {
  const name = schema?.$ref?.split('/').at(-1);
  if (schema?.type === 'array')
    return (value ?? []).flatMap((item) => complete(schema.items, item));
  if (name === 'WorkbenchState') return complete(resolve(schema).properties.jobs, value.jobs);
  if (!COMPLETE.has(name) || !isObject(value)) return [];
  const known = new Set();
  const collect = (node) => {
    const at = resolve(node);
    Object.keys(at.properties ?? {}).forEach((key) => known.add(key));
    (at.allOf ?? []).forEach(collect);
  };
  collect(schema);
  return Object.keys(value)
    .filter((key) => !known.has(key))
    .map((key) => `${name}: ${key} is not in the contract`);
}

/** Why a reply to `method path` does not fit the contract; empty when it fits. */
export function check(method, path, status, body) {
  if (!path.startsWith('/api/')) return [];
  const at = `${method} ${path} -> ${status}`;
  const operation = document.paths[template(path)]?.[method.toLowerCase()];
  const error = { $ref: '#/components/schemas/Error' };
  let schema = error;
  if (operation) {
    const response = resolve(operation.responses[status]);
    if (!response) return [`${at}: the status is not documented`];
    schema = response.content?.['application/json']?.schema ?? (status >= 400 ? error : null);
  } else if (![403, 404, 405, 415, 503].includes(status))
    return [`${at}: not an operation of the contract`];
  if (!schema || body === undefined) return [];
  return [...errors(schema, body), ...complete(schema, body)]
    .slice(0, 8)
    .map((text) => `${at}: ${text}`);
}
