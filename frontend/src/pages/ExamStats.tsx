import React, { useEffect, useState } from 'react';
import { ArrowLeft, Download, AlertTriangle, Users, Target, TrendingUp } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis, Cell } from 'recharts';
import { api } from '../services/api';
import type { ExamStatistics } from '../types';

interface Props {
  examId: number;
  onBack: () => void;
}

const Kpi: React.FC<{ label: string; value: string; icon: React.ReactNode }> = ({ label, value, icon }) => (
  <div className="bg-white rounded-2xl border border-slate-200 p-4 flex items-center gap-3">
    <div className="w-10 h-10 rounded-xl bg-blue-50 text-blue-700 flex items-center justify-center">{icon}</div>
    <div>
      <div className="text-xs text-slate-500">{label}</div>
      <div className="text-lg font-bold text-slate-900">{value}</div>
    </div>
  </div>
);

export const ExamStats: React.FC<Props> = ({ examId, onBack }) => {
  const [stats, setStats] = useState<ExamStatistics | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    api.getExamStats(examId).then(setStats).catch(() => setError('Could not load statistics for this exam.'));
  }, [examId]);

  if (error) return <div className="text-red-600 text-sm">{error}</div>;
  if (!stats) return <div className="text-slate-500 text-sm">Loading statistics…</div>;

  const hardest = stats.hardest_question;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <button onClick={onBack} className="p-2 rounded-lg hover:bg-slate-100">
            <ArrowLeft className="w-4 h-4" />
          </button>
          <div>
            <h1 className="text-xl font-bold text-slate-900" dir="auto">{stats.title}</h1>
            <p className="text-xs text-slate-500">Class results and question analysis</p>
          </div>
        </div>
        <a
          href={api.gradesExcelUrl(examId)}
          className="px-4 py-2 rounded-xl bg-emerald-600 text-white text-sm font-semibold flex items-center gap-2 hover:bg-emerald-700"
        >
          <Download className="w-4 h-4" /> Download grades (Excel)
        </a>
      </div>

      {stats.submissions === 0 ? (
        <div className="bg-white rounded-2xl border border-slate-200 p-8 text-center text-slate-500 text-sm">
          No answer sheets have been graded for this exam yet.
        </div>
      ) : (
        <>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <Kpi label="Answer sheets" value={`${stats.submissions}`} icon={<Users className="w-5 h-5" />} />
            <Kpi label="Average" value={`${stats.mean} / ${stats.max_total}`} icon={<TrendingUp className="w-5 h-5" />} />
            <Kpi label="Pass rate (≥50%)" value={`${stats.pass_rate_pct}%`} icon={<Target className="w-5 h-5" />} />
            <Kpi label="Answers to review" value={`${stats.needs_review}`} icon={<AlertTriangle className="w-5 h-5" />} />
          </div>

          <div className="grid md:grid-cols-2 gap-6">
            <div className="bg-white rounded-2xl border border-slate-200 p-4">
              <h3 className="text-sm font-semibold text-slate-800 mb-3">Score distribution</h3>
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={stats.distribution}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="range" tick={{ fontSize: 10 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="count" name="Students" fill="#2563eb" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="bg-white rounded-2xl border border-slate-200 p-4">
              <h3 className="text-sm font-semibold text-slate-800 mb-3">Average score per question (%)</h3>
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={stats.per_question}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="average_pct" name="Average %" radius={[4, 4, 0, 0]}>
                    {stats.per_question.map((q) => (
                      <Cell key={q.question_id} fill={hardest && q.question_id === hardest.question_id ? '#dc2626' : '#2563eb'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {hardest && (
            <div className="bg-amber-50 border border-amber-200 rounded-2xl p-4 text-sm text-amber-900">
              <b>Hardest question:</b> <span dir="auto">{hardest.label}</span> — class average {hardest.average_pct}%
              ({hardest.zero_count} students scored zero). This topic may need revisiting in the next lecture or section.
            </div>
          )}

          <div className="bg-white rounded-2xl border border-slate-200 overflow-hidden">
            <table className="w-full text-sm">
              <thead className="bg-slate-50 text-slate-600 text-xs">
                <tr>
                  <th className="text-start p-3">Question</th>
                  <th className="text-start p-3">Max</th>
                  <th className="text-start p-3">Average</th>
                  <th className="text-start p-3">Full marks</th>
                  <th className="text-start p-3">Zero</th>
                </tr>
              </thead>
              <tbody>
                {stats.per_question.map((q) => (
                  <tr key={q.question_id} className="border-t border-slate-100">
                    <td className="p-3 font-medium" dir="auto">{q.label}</td>
                    <td className="p-3">{q.max_marks}</td>
                    <td className="p-3">{q.average} ({q.average_pct}%)</td>
                    <td className="p-3">{q.full_marks_count}</td>
                    <td className="p-3">{q.zero_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
};
