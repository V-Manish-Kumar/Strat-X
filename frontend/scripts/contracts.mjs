import fs from 'node:fs'
import { createHash } from 'node:crypto'
const raw = fs.readFileSync(new URL('../../docs/contracts/openapi.v1.json', import.meta.url))
const spec = JSON.parse(raw)
const quote = JSON.stringify
function type(s) {
    if (!s) return 'unknown'
    if (s.$ref) return 'Schemas[' + quote(s.$ref.split('/').at(-1)) + ']'
    if (s.enum) return s.enum.map((x) => quote(x)).join(' | ')
    if (s.anyOf) return s.anyOf.map(type).join(' | ')
    if (s.type === 'array') return 'Array<' + type(s.items) + '>'
    if (s.properties)
        return shape(
            Object.entries(s.properties).map(([name, schema]) => ({
                name,
                schema,
                required: s.required?.includes(name),
            })),
        )
    if (s.type === 'object')
        return (
            'Record<string, ' +
            (typeof s.additionalProperties === 'object' ? type(s.additionalProperties) : 'unknown') +
            '>'
        )
    return (
        { integer: 'number', number: 'number', boolean: 'boolean', string: 'string', null: 'null' }[s.type] ??
        'unknown'
    )
}
function shape(ps) {
    return (
        '{' + ps.map((p) => quote(p.name) + (p.required ? '' : '?') + ': ' + type(p.schema)).join('; ') + '}'
    )
}
const paths = [],
    methods = []
for (const [path, ops] of Object.entries(spec.paths)) {
    const route = path.replace(/^\/api\/v1/, '')
    paths.push('`' + route.replace(/\{[^}]+\}/g, '${string}') + '`')
    for (const [method, op] of Object.entries(ops)) {
        const response = Object.entries(op.responses).find(([code]) => code.startsWith('2'))?.[1]
        const content = (x) => x?.content?.['application/json']?.schema
        methods.push(
            quote(method.toUpperCase() + ' ' + route) +
                ': {params:' +
                shape(op.parameters ?? []) +
                '; body:' +
                type(content(op.requestBody)) +
                '; result:' +
                type(content(response)) +
                '}',
        )
    }
}
const out = [
    '// Generated from FastAPI. Run npm run contracts. SHA-256 ' +
        createHash('sha256').update(raw).digest('hex'),
    'export type Schemas = {',
    ...Object.entries(spec.components.schemas).map(([k, v]) => quote(k) + ': ' + type(v)),
    '}',
    'export type Operations = {',
    ...methods,
    '}',
    'export type Route = ' + paths.join('\n | '),
    '',
].join('\n')
const target = new URL('../src/api/generated.ts', import.meta.url)
if (process.argv.includes('--check')) {
    if (!fs.existsSync(target) || fs.readFileSync(target, 'utf8').replaceAll('\r\n', '\n') !== out)
        throw Error('Run npm run contracts after updating OpenAPI.')
} else {
    fs.mkdirSync(new URL('../src/api/', import.meta.url), { recursive: true })
    fs.writeFileSync(target, out)
}
console.log(paths.length, 'API paths,', methods.length, 'operations checked')
