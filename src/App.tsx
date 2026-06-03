import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  Brain,
  CircleDot,
  GraduationCap,
  Layers3,
  LineChart,
  MousePointer2,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Waypoints,
} from "lucide-react";

type DataPoint = {
  id: number;
  x: number;
  y: number;
};

type ModelState = {
  slope: number;
  intercept: number;
};

type RegressionCase = {
  id: string;
  title: string;
  xLabel: string;
  yLabel: string;
  question: string;
  points: DataPoint[];
};

type Module = {
  title: string;
  subtitle: string;
  status: "active" | "planned";
  icon: typeof LineChart;
};

const width = 760;
const height = 480;
const padding = 46;

const regressionCases: RegressionCase[] = [
  {
    id: "reading",
    title: "책 읽은 시간과 단어 수",
    xLabel: "읽은 시간",
    yLabel: "기억한 단어",
    question: "책을 더 오래 읽으면 기억하는 단어 수가 어떻게 바뀔까요?",
    points: [
      { id: 1, x: 0.08, y: 0.18 },
      { id: 2, x: 0.2, y: 0.28 },
      { id: 3, x: 0.34, y: 0.38 },
      { id: 4, x: 0.48, y: 0.5 },
      { id: 5, x: 0.68, y: 0.66 },
      { id: 6, x: 0.86, y: 0.78 },
    ],
  },
  {
    id: "plants",
    title: "물 준 날과 식물 키",
    xLabel: "물 준 날",
    yLabel: "식물 키",
    question: "물을 준 날이 늘어나면 식물의 키는 어떤 선을 따라갈까요?",
    points: [
      { id: 1, x: 0.08, y: 0.2 },
      { id: 2, x: 0.22, y: 0.3 },
      { id: 3, x: 0.36, y: 0.42 },
      { id: 4, x: 0.5, y: 0.5 },
      { id: 5, x: 0.66, y: 0.61 },
      { id: 6, x: 0.84, y: 0.74 },
    ],
  },
  {
    id: "icecream",
    title: "기온과 아이스크림",
    xLabel: "기온",
    yLabel: "판매량",
    question: "더운 날에는 아이스크림 판매량을 어떻게 예측할 수 있을까요?",
    points: [
      { id: 1, x: 0.08, y: 0.14 },
      { id: 2, x: 0.22, y: 0.24 },
      { id: 3, x: 0.38, y: 0.36 },
      { id: 4, x: 0.52, y: 0.56 },
      { id: 5, x: 0.7, y: 0.72 },
      { id: 6, x: 0.88, y: 0.86 },
    ],
  },
  {
    id: "quiz",
    title: "연습 시간과 퀴즈 점수",
    xLabel: "연습 시간",
    yLabel: "퀴즈 점수",
    question: "연습 시간이 늘 때 점수도 같은 속도로 늘어날까요?",
    points: [
      { id: 1, x: 0.08, y: 0.22 },
      { id: 2, x: 0.22, y: 0.34 },
      { id: 3, x: 0.36, y: 0.46 },
      { id: 4, x: 0.52, y: 0.58 },
      { id: 5, x: 0.7, y: 0.7 },
      { id: 6, x: 0.86, y: 0.76 },
    ],
  },
];

const modules: Module[] = [
  {
    title: "Regression",
    subtitle: "데이터의 방향을 선으로 예측하기",
    status: "active",
    icon: LineChart,
  },
  {
    title: "Classification",
    subtitle: "서로 다른 데이터를 나누기",
    status: "planned",
    icon: CircleDot,
  },
  {
    title: "Neural Network",
    subtitle: "층마다 달라지는 계산 보기",
    status: "planned",
    icon: Brain,
  },
  {
    title: "CNN",
    subtitle: "그림 속 특징을 찾아내기",
    status: "planned",
    icon: Layers3,
  },
  {
    title: "RNN",
    subtitle: "앞의 순서를 기억하며 읽기",
    status: "planned",
    icon: Activity,
  },
  {
    title: "Transformer",
    subtitle: "단어들이 서로 주목하는 모습",
    status: "planned",
    icon: Waypoints,
  },
];

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}

function toScreen(point: Pick<DataPoint, "x" | "y">) {
  return {
    x: padding + point.x * (width - padding * 2),
    y: height - padding - point.y * (height - padding * 2),
  };
}

function fromScreen(clientX: number, clientY: number, rect: DOMRect) {
  const scaleX = rect.width / width;
  const scaleY = rect.height / height;
  const x = (clientX - rect.left - padding * scaleX) / ((width - padding * 2) * scaleX);
  const y = 1 - (clientY - rect.top - padding * scaleY) / ((height - padding * 2) * scaleY);

  return {
    x: clamp(x, 0, 1),
    y: clamp(y, 0, 1),
  };
}

function trainStep(points: DataPoint[], model: ModelState, learningRate: number) {
  const n = points.length;
  const gradients = points.reduce(
    (acc, point) => {
      const prediction = model.slope * point.x + model.intercept;
      const error = prediction - point.y;

      return {
        slope: acc.slope + (2 / n) * error * point.x,
        intercept: acc.intercept + (2 / n) * error,
      };
    },
    { slope: 0, intercept: 0 },
  );

  return {
    slope: model.slope - learningRate * gradients.slope,
    intercept: model.intercept - learningRate * gradients.intercept,
  };
}

function getLoss(points: DataPoint[], model: ModelState) {
  return (
    points.reduce((sum, point) => {
      const prediction = model.slope * point.x + model.intercept;
      return sum + (prediction - point.y) ** 2;
    }, 0) / points.length
  );
}

function getAverageError(points: DataPoint[], model: ModelState) {
  return (
    points.reduce((sum, point) => {
      const prediction = model.slope * point.x + model.intercept;
      return sum + Math.abs(prediction - point.y);
    }, 0) / points.length
  );
}

function makeInitialModel(points: DataPoint[]): ModelState {
  const first = points[0];
  const last = points[points.length - 1];

  return {
    slope: (last.y - first.y) * -0.25,
    intercept: 0.72,
  };
}

export default function App() {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [caseId, setCaseId] = useState(regressionCases[0].id);
  const activeCase = regressionCases.find((item) => item.id === caseId) ?? regressionCases[0];
  const [points, setPoints] = useState(activeCase.points);
  const [model, setModel] = useState<ModelState>(() => makeInitialModel(activeCase.points));
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [isTraining, setIsTraining] = useState(false);
  const [speed, setSpeed] = useState(0.08);
  const [steps, setSteps] = useState(0);
  const [showTeacherView, setShowTeacherView] = useState(false);

  const loss = useMemo(() => getLoss(points, model), [points, model]);
  const averageError = useMemo(() => getAverageError(points, model), [points, model]);
  const lineStart = toScreen({ x: 0, y: model.intercept });
  const lineEnd = toScreen({ x: 1, y: model.slope + model.intercept });
  const learnerMessage =
    averageError < 0.06
      ? "예측선이 데이터와 꽤 가까워졌어요."
      : averageError < 0.12
        ? "조금씩 가까워지고 있어요."
        : "아직 멀리 떨어진 점들이 보여요.";

  useEffect(() => {
    if (!isTraining) {
      return;
    }

    const timer = window.setInterval(() => {
      setModel((current) => trainStep(points, current, speed));
      setSteps((current) => current + 1);
    }, 90);

    return () => window.clearInterval(timer);
  }, [isTraining, points, speed]);

  function changeCase(nextCaseId: string) {
    const nextCase = regressionCases.find((item) => item.id === nextCaseId);

    if (!nextCase) {
      return;
    }

    setCaseId(nextCase.id);
    setPoints(nextCase.points);
    setModel(makeInitialModel(nextCase.points));
    setSteps(0);
    setIsTraining(false);
  }

  function updatePoint(id: number, clientX: number, clientY: number) {
    const rect = svgRef.current?.getBoundingClientRect();

    if (!rect) {
      return;
    }

    const nextPoint = fromScreen(clientX, clientY, rect);
    setPoints((current) =>
      current.map((point) => (point.id === id ? { ...point, ...nextPoint } : point)),
    );
  }

  function addPoint(clientX: number, clientY: number) {
    const rect = svgRef.current?.getBoundingClientRect();

    if (!rect) {
      return;
    }

    const nextPoint = fromScreen(clientX, clientY, rect);
    setPoints((current) => [
      ...current,
      { id: Math.max(...current.map((point) => point.id)) + 1, ...nextPoint },
    ]);
  }

  function resetLab() {
    setPoints(activeCase.points);
    setModel(makeInitialModel(activeCase.points));
    setSteps(0);
    setIsTraining(false);
  }

  function randomizePoints() {
    const nextPoints = Array.from({ length: 7 }, (_, index) => {
      const x = 0.08 + index * 0.14;
      const y = clamp(0.16 + x * 0.72 + (Math.random() - 0.5) * 0.22, 0.08, 0.92);

      return { id: index + 1, x, y };
    });

    setPoints(nextPoints);
    setModel({ slope: Math.random() - 0.5, intercept: 0.65 + Math.random() * 0.2 });
    setSteps(0);
    setIsTraining(false);
  }

  return (
    <main className="app-shell">
      <section className="top-bar" aria-label="Project overview">
        <div className="brand-row">
          <span className="brand-mark">cz</span>
          <div>
            <strong>codezero</strong>
            <span>AI learning simulator</span>
          </div>
        </div>
        <div className="mode-switch" aria-label="view mode">
          <button
            className={!showTeacherView ? "active" : ""}
            onClick={() => setShowTeacherView(false)}
            type="button"
          >
            <BookOpen size={16} />
            학생
          </button>
          <button
            className={showTeacherView ? "active" : ""}
            onClick={() => setShowTeacherView(true)}
            type="button"
          >
            <GraduationCap size={16} />
            교사
          </button>
        </div>
      </section>

      <section className="intro-panel">
        <div>
          <p className="eyebrow">Regression Lab</p>
          <h1>데이터 점을 움직이며 예측선이 배우는 과정을 관찰합니다.</h1>
        </div>
        <p>
          생활 속 사례를 골라 데이터를 만들고, 선이 점들과 가까워지는 과정을
          보며 회귀와 오차의 의미를 익힙니다.
        </p>
      </section>

      <section className="workspace" aria-label="Regression simulator">
        <aside className="lab-sidebar">
          <div>
            <p className="eyebrow">case</p>
            <h2>{activeCase.title}</h2>
            <p>{activeCase.question}</p>
          </div>

          <div className="case-list" aria-label="Regression examples">
            {regressionCases.map((item) => (
              <button
                className={item.id === caseId ? "case-button active" : "case-button"}
                key={item.id}
                onClick={() => changeCase(item.id)}
                type="button"
              >
                {item.title}
              </button>
            ))}
          </div>

          <div className="control-group">
            <button className="primary-button" onClick={() => setIsTraining((value) => !value)}>
              {isTraining ? <Pause size={18} /> : <Play size={18} />}
              {isTraining ? "멈추기" : "학습 시작"}
            </button>
            <button className="icon-button" onClick={resetLab} aria-label="초기화" title="초기화">
              <RotateCcw size={18} />
            </button>
            <button
              className="icon-button"
              onClick={randomizePoints}
              aria-label="새 데이터"
              title="새 데이터"
            >
              <RefreshCw size={18} />
            </button>
          </div>

          {showTeacherView ? (
            <label className="slider-label">
              <span>학습 속도</span>
              <input
                type="range"
                min="0.02"
                max="0.18"
                step="0.01"
                value={speed}
                onChange={(event) => setSpeed(Number(event.target.value))}
              />
            </label>
          ) : null}

          <div className="observation-panel">
            <div>
              <BarChart3 size={18} />
              <strong>{learnerMessage}</strong>
            </div>
            <p>회색 선은 각 데이터가 예측선과 얼마나 떨어져 있는지 보여줍니다.</p>
          </div>

          <div className="metric-grid">
            <div>
              <span>평균 오차</span>
              <strong>{averageError.toFixed(3)}</strong>
            </div>
            <div>
              <span>학습 횟수</span>
              <strong>{steps}</strong>
            </div>
            {showTeacherView ? (
              <>
                <div>
                  <span>Loss</span>
                  <strong>{loss.toFixed(4)}</strong>
                </div>
                <div>
                  <span>Slope</span>
                  <strong>{model.slope.toFixed(2)}</strong>
                </div>
              </>
            ) : null}
          </div>
        </aside>

        <div className="canvas-stage">
          <div className="stage-toolbar">
            <span>
              <MousePointer2 size={16} />
              점을 드래그하거나 빈 공간을 두 번 눌러 데이터를 추가하세요
            </span>
            <span>
              {activeCase.xLabel} {"->"} {activeCase.yLabel}
            </span>
          </div>
          <svg
            ref={svgRef}
            className="regression-canvas"
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label="Interactive regression chart"
            onPointerMove={(event) => {
              if (selectedId !== null) {
                updatePoint(selectedId, event.clientX, event.clientY);
              }
            }}
            onPointerUp={() => setSelectedId(null)}
            onPointerLeave={() => setSelectedId(null)}
            onDoubleClick={(event) => addPoint(event.clientX, event.clientY)}
          >
            <rect x="0" y="0" width={width} height={height} className="plot-bg" />
            {Array.from({ length: 6 }, (_, index) => {
              const value = padding + index * ((width - padding * 2) / 5);
              return (
                <line
                  key={`v-${value}`}
                  x1={value}
                  x2={value}
                  y1={padding}
                  y2={height - padding}
                  className="grid-line"
                />
              );
            })}
            {Array.from({ length: 5 }, (_, index) => {
              const value = padding + index * ((height - padding * 2) / 4);
              return (
                <line
                  key={`h-${value}`}
                  x1={padding}
                  x2={width - padding}
                  y1={value}
                  y2={value}
                  className="grid-line"
                />
              );
            })}
            <text x={width / 2} y={height - 10} className="axis-label">
              {activeCase.xLabel}
            </text>
            <text x="16" y={height / 2} className="axis-label vertical">
              {activeCase.yLabel}
            </text>
            <line
              x1={padding}
              x2={width - padding}
              y1={height - padding}
              y2={height - padding}
              className="axis-line"
            />
            <line
              x1={padding}
              x2={padding}
              y1={padding}
              y2={height - padding}
              className="axis-line"
            />
            <line
              x1={lineStart.x}
              y1={lineStart.y}
              x2={lineEnd.x}
              y2={lineEnd.y}
              className="prediction-line"
            />
            {points.map((point) => {
              const screenPoint = toScreen(point);
              const prediction = toScreen({
                x: point.x,
                y: model.slope * point.x + model.intercept,
              });
              const error = Math.abs(model.slope * point.x + model.intercept - point.y);

              return (
                <g key={point.id}>
                  <line
                    x1={screenPoint.x}
                    y1={screenPoint.y}
                    x2={prediction.x}
                    y2={prediction.y}
                    className={error > 0.14 ? "error-line high" : "error-line"}
                  />
                  <circle
                    cx={screenPoint.x}
                    cy={screenPoint.y}
                    r="10"
                    className="data-point"
                    onPointerDown={(event) => {
                      event.currentTarget.setPointerCapture(event.pointerId);
                      setSelectedId(point.id);
                    }}
                  />
                </g>
              );
            })}
          </svg>
        </div>
      </section>

      <section className="research-notes" aria-label="Design principles">
        <article>
          <h3>직접 조작</h3>
          <p>코딩 전에 데이터를 만지고 모델 반응을 보는 흐름을 우선합니다.</p>
        </article>
        <article>
          <h3>생활 사례</h3>
          <p>추상 좌표 대신 아이들이 설명할 수 있는 상황으로 회귀를 시작합니다.</p>
        </article>
        <article>
          <h3>연구 확장</h3>
          <p>학생의 조작 과정과 이해 변화를 기록할 수 있는 구조로 확장합니다.</p>
        </article>
      </section>

      <section className="module-strip" aria-label="AI concept roadmap">
        {modules.map((module) => {
          const Icon = module.icon;

          return (
            <article className={module.status === "active" ? "module active" : "module"} key={module.title}>
              <Icon size={20} />
              <div>
                <h3>{module.title}</h3>
                <p>{module.subtitle}</p>
              </div>
              <span>{module.status === "active" ? "open" : "soon"}</span>
            </article>
          );
        })}
      </section>
    </main>
  );
}
