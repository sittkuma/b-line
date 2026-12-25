// The parts of the Dory GNOME extension that need no GNOME (gnome-extension/dory@sittkuma.github.io/format.js):
//   node tests/install/test-gnome-dory.mjs
import {readFileSync} from 'node:fs';
import {isDeepStrictEqual as same} from 'node:util';

const source = readFileSync(new URL('../../gnome-extension/dory@sittkuma.github.io/format.js', import.meta.url), 'utf8');
const {requestBody, parseEvent, errorMessage, markup} =
    await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
let failed = 0, checks = 0;
const check = (what, got, want) => {
    checks++;
    if (same(got, want))
        return;
    failed++;
    console.log(`FAIL  ${what}\n  got  ${JSON.stringify(got)}\n  want ${JSON.stringify(want)}`);
};

const messages = [{role: 'user', content: 'hi'}];
const options = {loops: 3, thinking: 'off', maxTokens: 100, instructions: ' '};
let body = requestBody(messages, options, 4);
check('no instructions, no system turn', body.messages, messages);
check('thinking off', [body.chat_template_kwargs, body.reasoning_effort], [{enable_thinking: false}, undefined]);
check('loops', body.dory_loops, 3);
check('loops over the server\'s most', requestBody(messages, options, 2).dory_loops, 2);
check('a server without loops is not sent any', 'dory_loops' in requestBody(messages, options, 0), false);
body = requestBody(messages, {...options, thinking: 'medium', instructions: 'Be brief.'}, 4);
check('efficient thinking', [body.reasoning_effort, body.chat_template_kwargs], ['medium', undefined]);
check('instructions come first', body.messages[0], {role: 'system', content: 'Be brief.'});
check('full thinking', requestBody(messages, {...options, thinking: 'full'}, 4).chat_template_kwargs, {enable_thinking: true});

check('blank line', parseEvent(''), null);
check('end', parseEvent('data: [DONE]'), null);
check('comment', parseEvent(': keep-alive'), null);
check('text', parseEvent('data: {"choices":[{"delta":{"content":"a"}}]}'), {text: 'a', reasoning: '', finish: '', usage: null});
check('usage only', parseEvent('data: {"choices":[],"usage":{"completion_tokens":5}}').usage, {completion_tokens: 5});
let thrown = '';
try { parseEvent('data: {"error":{"message":"boom"}}'); } catch (error) { thrown = error.message; }
check('error event', thrown, 'boom');
check('error reply', errorMessage(400, '{"error":{"message":"too long"}}'), 'too long');
check('error reply, not JSON', errorMessage(502, '<html>'), 'The server answered with status 502.');

check('escaped', markup('a < b & <i>c</i>'), 'a &lt; b &amp; &lt;i&gt;c&lt;/i&gt;');
check('bold and code', markup('**x** and `y<z`'), '<b>x</b> and <tt>y&lt;z</tt>');
check('heading', markup('## A **b** c'), '<b>A b c</b>');
check('bullet', markup('- one\n  * two'), '• one\n  • two');
check('fence', markup('```c\nif (a<b) **p;\n```\nend'), '<tt>if (a&lt;b) **p;</tt>\nend');
check('an unfinished fence', markup('```\nx'), '<tt>x</tt>');
// whatever arrives, half of a pair included, the tags nest
for (const text of ['**a `b** c`', '`a **b` c**', '**a', '`a', '**`a`**', '# `x` **y**', '**a\nb**', '***a***', '** **']) {
    const open = [];
    let good = true;
    for (const [, close, tag] of markup(text).matchAll(/<(\/?)(\w+)>/g)) {
        if (!close)
            open.push(tag);
        else if (open.pop() !== tag)
            good = false;
    }
    check(`well formed: ${JSON.stringify(text)}`, good && !open.length, true);
}
console.log(`test-gnome-dory: ${checks} checks, ${failed} failed`);
process.exit(failed ? 1 : 0);
