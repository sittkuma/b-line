// The parts with no GNOME in them: what a request says, reading the reply's event stream, and an answer's formatting.
// Kept apart so that plain Node can test them (tests/install/test-gnome-dory.mjs).

// The body of a chat request. maxLoops: what /v1/models reports (0 = the server has no choice of loops).
export function requestBody(messages, {loops, thinking, maxTokens, instructions}, maxLoops) {
    const body = {
        messages: instructions?.trim()
            ? [{role: 'system', content: instructions.trim()}, ...messages] : [...messages],
        stream: true,
        stream_options: {include_usage: true},
        max_tokens: maxTokens,
    };
    // Dory's template knows three modes: no thinking, "efficient" (reasoning_effort medium) and full.
    if (thinking === 'medium')
        body.reasoning_effort = 'medium';
    else
        body.chat_template_kwargs = {enable_thinking: thinking === 'full'};
    if (maxLoops > 0)
        body.dory_loops = Math.min(loops, maxLoops);
    return body;
}

// One line of the event stream: null for what carries nothing, else {text, reasoning, finish, usage}.
export function parseEvent(line) {
    if (!line.startsWith('data:'))
        return null;
    const data = line.slice(5).trim();
    if (!data || data === '[DONE]')
        return null;
    const event = JSON.parse(data);
    if (event.error)
        throw new Error(event.error.message ?? 'The server reported an error.');
    const choice = event.choices?.[0];
    return {
        text: choice?.delta?.content ?? '',
        reasoning: choice?.delta?.reasoning ?? choice?.delta?.reasoning_content ?? '',
        finish: choice?.finish_reason ?? '',
        usage: event.usage ?? null,
    };
}

// The message inside an error reply, or a plain one from its HTTP status.
export function errorMessage(status, body) {
    try {
        const message = JSON.parse(body)?.error?.message;
        if (message)
            return message;
    } catch {
        // not JSON
    }
    return `The server answered with status ${status}.`;
}

const escape = text => text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// An answer's Markdown as Pango markup: code, bold and headings. Everything is escaped first, code is taken out before
// bold is looked for, and tags open and close inside one line, so the result is always well formed.
export function markup(text) {
    let fenced = false;
    const lines = [];
    for (const line of text.split('\n')) {
        if (/^\s*```/.test(line)) {
            fenced = !fenced;
            continue;
        }
        if (fenced) {
            lines.push(`<tt>${escape(line)}</tt>`);
            continue;
        }
        const heading = line.match(/^#{1,6}\s+(.*)$/);
        const bullet = line.replace(/^(\s*)[-*+]\s+/, '$1• ');
        const inline = (heading ? heading[1].replace(/\*\*/g, '') : bullet).split(/(`[^`]+`)/).map((part, i) =>
            i % 2 ? `<tt>${escape(part.slice(1, -1))}</tt>` : escape(part)).join('');
        // bold only around text without a tag of its own
        const bold = inline.replace(/\*\*([^*<>]+)\*\*/g, '<b>$1</b>');
        lines.push(heading ? `<b>${bold}</b>` : bold);
    }
    return lines.join('\n');
}
