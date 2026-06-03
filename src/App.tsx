import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Brain,
  CircleDot,
  Layers3,
  LineChart,
  MousePointer2,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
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

type Module = {
  title: string;
  subtitle: string;
  status: "active" | "planned";
  icon: typeof LineChart;
};

const width = 760;
const height = 480;
const padding = 42;

const initialPoints: DataPoint[] = [
  { id: 1, x: 0.1, y: 0.22 },
  { id: 2, x: 0.24, y: 0.31 },
  { id: 3, x: 0.38, y: 0.42 },
  { id: 4, x: 0.52, y: 0.57 },
  { id: 5, x: 0.7, y: 0.68 },
  { id: 6, x: 0.86, y: 0.82 },
];

const modules: Module[] = [
  {
    title: "Regression",
    subtitle: "점들이 말하는 방향 찾기",
    status: "active",
    icon: LineChart,
  },
  {
    title: "Classification",
    subtitle: "색깔이 다른 데이터를 나누기",
    status: "planned",
    icon: CircleDot,
  },
  {
    title: "Neural Network",
    subtitle: "작은 계산들이 층을 이루는 모습",
    status: "planned",
    icon: Brain,
  },
  {
    title: "CNN",
    subtitle: "그림에서 특징을 발견하기",
    status: "planned",
    icon: Layers3,
  },
  {
    title: "RNN",
    subtitle: "순서를 기억하며 예측하기",
    status: "planned",
    icon: Activity,
  },
  {
    title: "Transformer",
    subtitle: "단어들이 서로를 바라보는 방식",
    status: "planned",
    icon: Waypoints,
  },
];

function toScreen(point: Pick<DataPoint, "x" | "y">) {
  return {
    x: padding + point.x * (width - padding * 2),
    y: height - padding - point.y * (height - padding * 2),
  };
}

function fromScreen(clientX: number, clientY: number, rect: DOMRect) {
  const x = (clientX - rect.left - padding) / (rect.width - padding * 2);
  const y = 1 - (clientY - rect.top - padding) / (rect.height - padding * 2);

  return {
    x: clamp(x, 0, 1),
    y: clamp(y, 0, 1),
  };
}

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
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

export default function App() {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [points, setPoints] = useState(initialPoints);
  const [model, setModel] = useState<ModelState>({ slope: -0.25, intercept: 0.78 });
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [isTraining, setIsTraining] = useState(false);
  const [speed, setSpeed] = useState(0.08);
  const [steps, setSteps] = useState(0);

  const loss = useMemo(() => getLoss(points, model), [points, model]);
  const lineStart = toScreen({ x: 0, y: model.intercept });
  const lineEnd = toScreen({ x: 1, y: model.slope + model.intercept });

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
    setPoints(initialPoints);
    setModel({ slope: -0.25, intercept: 0.78 });
    setSteps(0);
    setIsTraining(false);
  }

  function randomizePoints() {
    const nextPoints = Array.from({ length: 7 }, (_, index) => {
      const x = 0.08 + index * 0.14;
      const y = clamp(0.18 + x * 0.7 + (Math.random() - 0.5) * 0.2, 0.08, 0.92);

      return { id: index + 1, x, y };
    });

    setPoints(nextPoints);
    setModel({ slope: Math.random() - 0.5, intercept: Math.random() });
    setSteps(0);
    setIsTraining(false);
  }

  return (
    <main className="app-shell">
      <section className="hero-panel">
        <div className="brand-row">
          <span className="brand-mark">cz</span>
          <span className="brand-name">codezero</span>
        </div>
        <div className="hero-copy">
          <p className="eyebrow">AI learning simulator</p>
          <h1>데이터를 만지면, 인공지능의 생각이 보입니다.</h1>
          <p>
            회귀부터 Transformer까지, 초등학생이 직접 입력한 데이터로 모델의
            움직임을 관찰하는 웹 기반 시뮬레이터입니다.
          </p>
        </div>
        <div className="hero-stats" aria-label="project summary">
          <div>
            <strong>01</strong>
            <span>working lab</span>
          </div>
          <div>
            <strong>06</strong>
            <span>AI concepts</span>
          </div>
          <div>
            <strong>MIT</strong>
            <span>public research</span>
          </div>
        </div>
      </section>

      <section className="workspace" aria-label="Regression simulator">
        <aside className="lab-sidebar">
          <div>
            <p className="eyebrow">current module</p>
            <h2>Regression Lab</h2>
            <p>
              점을 옮기거나 빈 공간을 눌러 새 데이터를 넣어보세요. 학습을
              시작하면 선이 점들과 가까워지도록 스스로 조정됩니다.
            </p>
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

          <div className="metric-grid">
            <div>
              <span>Loss</span>
              <strong>{loss.toFixed(4)}</strong>
            </div>
            <div>
              <span>Steps</span>
              <strong>{steps}</strong>
            </div>
            <div>
              <span>Slope</span>
              <strong>{model.slope.toFixed(2)}</strong>
            </div>
            <div>
              <span>Bias</span>
              <strong>{model.intercept.toFixed(2)}</strong>
            </div>
          </div>
        </aside>

        <div className="canvas-stage">
          <div className="stage-toolbar">
            <span>
              <MousePointer2 size={16} />
              데이터 점을 움직여 보세요
            </span>
            <span>
              <Sparkles size={16} />
              선은 예측입니다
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
            <rect x="0" y="0" width={width} height={height} rx="0" className="plot-bg" />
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

              return (
                <g key={point.id}>
                  <line
                    x1={screenPoint.x}
                    y1={screenPoint.y}
                    x2={prediction.x}
                    y2={prediction.y}
                    className="error-line"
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
