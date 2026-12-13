import { Fragment, type ReactNode } from "react";

export interface ChatCitationSource {
    document_id: string;
    document_name?: string | null;
    page_start: number | null;
    page_end?: number | null;
    score?: number;
}

interface ChatMessageContentProps {
    content: string;
    sources?: ChatCitationSource[];
    sourcesLabel?: string;
    plainText?: boolean;
    onCitationClick?: (source: { document_id: string; page_start: number | null }) => void;
}

/**
 * Render safe React chat message blocks (headings, bullet/numbered lists, paragraphs)
 * with inline bold, italic, code, and interactive [N] source citation badges.
 */
export default function ChatMessageContent({
    content,
    sources,
    sourcesLabel = "แหล่งอ้างอิง",
    plainText = false,
    onCitationClick,
}: ChatMessageContentProps) {
    if (plainText) {
        return <span className="whitespace-pre-wrap">{content}</span>;
    }

    const renderCitationBadge = (num: number, rawToken: string, key: string): ReactNode => {
        if (!sources || num < 1 || num > sources.length) {
            return rawToken;
        }
        const src = sources[num - 1];
        const title = src.document_name ?? `เอกสาร [${num}]`;
        return (
            <button
                type="button"
                key={key}
                onClick={() => onCitationClick?.({ document_id: src.document_id, page_start: src.page_start })}
                className="citation-marker"
                title={title}
                aria-label={`${sourcesLabel} ${num}: ${src.document_name ?? `เอกสาร ${num}`}`}
            >
                {num}
            </button>
        );
    };

    const renderInline = (text: string, keyPrefix: string): ReactNode[] => {
        const nodes: ReactNode[] = [];
        let cursor = 0;
        let textStart = 0;
        let partIdx = 0;

        const flushText = (end: number) => {
            if (end > textStart) {
                nodes.push(text.slice(textStart, end));
            }
        };

        while (cursor < text.length) {
            // Inline code: `code`
            if (text[cursor] === "`") {
                const closeIdx = text.indexOf("`", cursor + 1);
                if (closeIdx > cursor + 1) {
                    flushText(cursor);
                    nodes.push(
                        <code
                            key={`${keyPrefix}-code-${partIdx++}`}
                            className="chat-md-code px-1 py-0.5 rounded bg-steel-100 text-[0.9em] font-mono"
                        >
                            {text.slice(cursor + 1, closeIdx)}
                        </code>
                    );
                    cursor = closeIdx + 1;
                    textStart = cursor;
                    continue;
                }
            }

            // Bold: **text**
            if (text.startsWith("**", cursor)) {
                const closeIdx = text.indexOf("**", cursor + 2);
                if (closeIdx > cursor + 2) {
                    flushText(cursor);
                    const inner = text.slice(cursor + 2, closeIdx);
                    nodes.push(
                        <strong key={`${keyPrefix}-b-${partIdx++}`} className="font-semibold text-steel-900">
                            {renderInline(inner, `${keyPrefix}-b${partIdx}`)}
                        </strong>
                    );
                    cursor = closeIdx + 2;
                    textStart = cursor;
                    continue;
                }
            }

            // Italic: *text* (only when not ** and non-whitespace edges)
            if (text[cursor] === "*" && !text.startsWith("**", cursor)) {
                const nextChar = text[cursor + 1];
                if (nextChar && !/\s/.test(nextChar) && nextChar !== "*") {
                    let closeIdx = cursor + 1;
                    while (closeIdx < text.length) {
                        closeIdx = text.indexOf("*", closeIdx);
                        if (closeIdx === -1) break;
                        if (
                            !text.startsWith("**", closeIdx) &&
                            text[closeIdx - 1] !== "*" &&
                            !/\s/.test(text[closeIdx - 1])
                        ) {
                            break;
                        }
                        closeIdx += 1;
                    }
                    if (closeIdx > cursor + 1) {
                        flushText(cursor);
                        const inner = text.slice(cursor + 1, closeIdx);
                        nodes.push(
                            <em key={`${keyPrefix}-i-${partIdx++}`}>
                                {renderInline(inner, `${keyPrefix}-i${partIdx}`)}
                            </em>
                        );
                        cursor = closeIdx + 1;
                        textStart = cursor;
                        continue;
                    }
                }
            }

            // Citation badge: [N]
            if (text[cursor] === "[") {
                const match = /^\[(\d+)\]/.exec(text.slice(cursor));
                if (match) {
                    flushText(cursor);
                    const num = parseInt(match[1], 10);
                    nodes.push(renderCitationBadge(num, match[0], `${keyPrefix}-cit-${partIdx++}`));
                    cursor += match[0].length;
                    textStart = cursor;
                    continue;
                }
            }

            cursor += 1;
        }

        flushText(text.length);
        return nodes;
    };

    const lines = content.replace(/\r\n?/g, "\n").split("\n");
    const blocks: ReactNode[] = [];
    let paragraphLines: string[] = [];
    let listItems: string[] = [];
    let listType: "ul" | "ol" | null = null;
    let blockIdx = 0;

    const flushParagraph = () => {
        if (paragraphLines.length === 0) return;
        const currentLines = paragraphLines;
        paragraphLines = [];
        const pKey = `p-${blockIdx++}`;
        blocks.push(
            <p key={pKey} className="chat-md-p mb-2 last:mb-0">
                {currentLines.map((line, lineIdx) => (
                    <Fragment key={`${pKey}-l-${lineIdx}`}>
                        {lineIdx > 0 && <br />}
                        {renderInline(line, `${pKey}-l${lineIdx}`)}
                    </Fragment>
                ))}
            </p>
        );
    };

    const flushList = () => {
        if (listItems.length === 0 || !listType) return;
        const currentItems = listItems;
        const currentType = listType;
        listItems = [];
        listType = null;
        const listKey = `${currentType}-${blockIdx++}`;
        if (currentType === "ul") {
            blocks.push(
                <ul key={listKey} className="chat-md-list list-disc pl-5 space-y-1.5 my-2 last:mb-0">
                    {currentItems.map((item, idx) => (
                        <li key={`${listKey}-li-${idx}`}>{renderInline(item, `${listKey}-li${idx}`)}</li>
                    ))}
                </ul>
            );
        } else {
            blocks.push(
                <ol key={listKey} className="chat-md-ol list-decimal pl-5 space-y-1.5 my-2 last:mb-0">
                    {currentItems.map((item, idx) => (
                        <li key={`${listKey}-li-${idx}`}>{renderInline(item, `${listKey}-li${idx}`)}</li>
                    ))}
                </ol>
            );
        }
    };

    for (const line of lines) {
        const headingMatch = /^\s*#{1,4}\s+(.+)$/.exec(line);
        if (headingMatch) {
            flushParagraph();
            flushList();
            const hKey = `h-${blockIdx++}`;
            blocks.push(
                <h4 key={hKey} className="chat-md-heading font-semibold text-steel-900 mt-3 mb-1.5 first:mt-0">
                    {renderInline(headingMatch[1].trim(), hKey)}
                </h4>
            );
            continue;
        }

        const ulMatch = /^\s*[-*•]\s+(.+)$/.exec(line);
        if (ulMatch) {
            flushParagraph();
            if (listType !== "ul") {
                flushList();
                listType = "ul";
            }
            listItems.push(ulMatch[1]);
            continue;
        }

        const olMatch = /^\s*\d+[.)]\s+(.+)$/.exec(line);
        if (olMatch) {
            flushParagraph();
            if (listType !== "ol") {
                flushList();
                listType = "ol";
            }
            listItems.push(olMatch[1]);
            continue;
        }

        if (line.trim() === "") {
            flushParagraph();
            flushList();
            continue;
        }

        flushList();
        paragraphLines.push(line);
    }

    flushParagraph();
    flushList();

    return <>{blocks.length > 0 ? blocks : <span className="whitespace-pre-wrap">{content}</span>}</>;
}
