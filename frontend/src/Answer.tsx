import Markdown from "react-markdown";
import gfm from "remark-gfm";
export default function Answer({ text }: { text: string }) {
  return (
    <div className="markdown">
      <Markdown remarkPlugins={[gfm]} skipHtml components={{ img: () => null }}>
        {text}
      </Markdown>
    </div>
  );
}
