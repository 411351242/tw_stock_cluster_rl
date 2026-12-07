import React from 'react';
import { ArrowLeft, ArrowRight, RotateCcw } from 'lucide-react';

export interface WorkflowNavStep<T extends string = string> {
  id: T;
  index: string;
  label: string;
  shortTitle: string;
}

interface WorkflowStepperProps<T extends string> {
  items: ReadonlyArray<WorkflowNavStep<T>>;
  activeId: T;
  onSelect: (id: T) => void;
}

export function WorkflowStepper<T extends string>({
  items,
  activeId,
  onSelect,
}: WorkflowStepperProps<T>) {
  const currentIdx = Math.max(
    0,
    items.findIndex((item) => item.id === activeId)
  );
  const prevItem = currentIdx > 0 ? items[currentIdx - 1] : null;
  const nextItem = currentIdx < items.length - 1 ? items[currentIdx + 1] : null;
  const firstItem = items[0];

  const handleNavigate = (targetId: T) => {
    onSelect(targetId);
    if (typeof window !== 'undefined') {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  };

  return (
    <nav
      aria-label="資料科學章節步驟導覽"
      className="bg-[#0F172A] border border-slate-800/90 rounded-lg px-4 py-3.5 sm:px-5 flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3"
    >
      <div className="flex items-center justify-start">
        {prevItem ? (
          <button
            type="button"
            onClick={() => handleNavigate(prevItem.id)}
            className="w-full sm:w-auto px-4 py-2 text-xs font-medium bg-[#161F30] text-slate-200 border border-slate-700/80 rounded-md hover:border-slate-500 hover:text-white transition-colors inline-flex items-center justify-center gap-2 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <ArrowLeft className="w-3.5 h-3.5 shrink-0 text-slate-400" />
            <span>上一步：{prevItem.index}. {prevItem.shortTitle}</span>
          </button>
        ) : (
          <span className="text-xs text-slate-500 font-mono-tabular whitespace-nowrap px-1">
            資料科學實驗起點（步驟 01）
          </span>
        )}
      </div>

      <div className="flex items-center justify-center gap-3">
        <span className="text-xs font-mono-tabular text-slate-400 whitespace-nowrap">
          步驟 <strong className="text-slate-100">{currentIdx + 1}</strong> / {items.length}
        </span>
        <div
          className="hidden md:flex items-center gap-1"
          aria-hidden="true"
        >
          {items.map((item, idx) => (
            <button
              key={item.id}
              type="button"
              onClick={() => handleNavigate(item.id)}
              title={item.label}
              className={`h-1.5 rounded-sm transition-colors cursor-pointer ${
                idx === currentIdx
                  ? 'w-5 bg-sky-400'
                  : idx < currentIdx
                    ? 'w-2.5 bg-sky-500/45 hover:bg-sky-400/70'
                    : 'w-2.5 bg-slate-700 hover:bg-slate-500'
              }`}
            />
          ))}
        </div>
      </div>

      <div className="flex items-center justify-end">
        {nextItem ? (
          <button
            type="button"
            onClick={() => handleNavigate(nextItem.id)}
            className="w-full sm:w-auto px-4 py-2 text-xs font-medium bg-sky-500 text-slate-950 rounded-md hover:bg-sky-400 transition-colors inline-flex items-center justify-center gap-2 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <span>下一步：{nextItem.index}. {nextItem.shortTitle}</span>
            <ArrowRight className="w-3.5 h-3.5 shrink-0" />
          </button>
        ) : firstItem ? (
          <button
            type="button"
            onClick={() => handleNavigate(firstItem.id)}
            className="w-full sm:w-auto px-4 py-2 text-xs font-medium bg-[#161F30] text-sky-300 border border-sky-500/40 rounded-md hover:bg-sky-500/15 transition-colors inline-flex items-center justify-center gap-2 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5 shrink-0" />
            <span>回到起點：{firstItem.index}. {firstItem.shortTitle}</span>
          </button>
        ) : null}
      </div>
    </nav>
  );
}
