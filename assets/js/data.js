const SITE_META = {
  shortName: "TriCoD",
  title:
    "Towards Safe and Robust Autonomous Vehicle Platooning: A Self-Organizing Cooperative Decision-making Framework",
  subtitle:
    "Twin-World Safety-Enhanced Data-Model-Knowledge Triple-Driven Adaptive Cooperative Control",
  venue: "IEEE Transactions on Vehicular Technology",
  year: "2026",
  authors: [
    { name: "Chengkai Xu", url: "https://perfectxu88.github.io/" },
    { name: "Zihao Deng", url: "#" },
    { name: "Jiaqi Liu", url: "https://jiaaqiliu.github.io//" },
    {
      name: "Aijing Kong",
      url: "#"
    },
    { name: "Yu Tang", url: "#" },
    {
      name: "Chao Huang",
      url: "https://www.polyu.edu.hk/ise/people/academic-staff/chao-huang/"
    },
    {
      name: "Peng Hang",
      url: "https://tops.tongji.edu.cn/info/1031/1383.htm"
    }
  ],
  affiliations: [
    "Tongji University",
    "The Hong Kong Polytechnic University",
    "UNC-Chapel Hill"
  ],
  buttons: [
    {
      label: "Paper PDF",
      href: "https://arxiv.org/abs/2408.09468",
      type: "primary",
      target: "_blank"
    },
    {
      label: "GitHub",
      href: "https://github.com/PerfectXu88/Towards",
      type: "secondary",
      target: "_blank"
    },
    { label: "Videos", href: "#videos", type: "secondary" },
    { label: "Citation", href: "#citation", type: "secondary" }
  ],
  downloads: {
    paper: "https://arxiv.org/abs/2408.09468",
    code: "https://github.com/PerfectXu88/Towards/tree/main/TRICOD"
  }
};

const ABSTRACT =
  "In hybrid traffic environments where autonomous vehicles coexist with human-driven vehicles, maintaining safe and adaptive platoon decisions is difficult under disturbances such as human interference, traffic accidents, and fluctuating flow. TriCoD integrates reinforcement learning, model-based control, and domain knowledge in a twin-world safety-enhanced framework. It adaptively switches between data-driven and model-driven strategies to support secure and efficient platoon reconfiguration across high-risk scenarios, validated through software-in-the-loop and hardware-in-the-loop experiments.";

const CONTRIBUTIONS = [
  "A hybrid decision framework that unifies data-driven learning, model-based control, and traffic-domain knowledge for autonomous platooning.",
  "A twin-world safety projection mechanism to improve online decision reliability while preserving adaptability in mixed traffic.",
  "Comprehensive SIL and HIL validation showing stronger safety-robustness trade-offs across multiple challenging scenarios."
];

const HIGHLIGHTS = [
  {
    metric: "100%",
    label: "Pass Rate",
    detail: "Maintained in key benchmark settings"
  },
  {
    metric: "0.00",
    label: "Collision Rate",
    detail: "Achieved by TriCoD in core scenario evaluations"
  },
  {
    metric: "6 ms",
    label: "HIL Decision Time",
    detail: "Average latency reported on the HIL platform"
  },
  {
    metric: "4 Tables",
    label: "Data Coverage",
    detail: "Benchmarks, transfer, and extended scenario evaluations"
  }
];

const FIGURES = [
  {
    id: "Fig.3",
    title: "TriCoD Framework Overview",
    caption:
      "Two tightly coupled layers combine DRL-based adaptive decision-making and model-based control.",
    mediaPath: "assets/images/framework.png",
    status: "available"
  }
];

const TABLES = {
  table2: {
    title: "Table II. Performance Metrics vs. DRL Benchmarks",
    caption:
      "Comparison of Reward, Average Speed, and Average Headway across three scenarios.",
    searchable: true,
    sortable: true,
    columns: ["Scenario", "Model", "Reward", "Avg. Speed", "Avg. HWD"],
    rows: [
      ["Sce-1", "A2C", "18.93", "22.23", "10.00"],
      ["Sce-1", "DQN", "9.47", "25.18", "20.06"],
      ["Sce-1", "PPO", "22.10", "23.83", "13.85"],
      ["Sce-1", "RPPO", "17.43", "17.57", "9.73"],
      ["Sce-1", "Ours", "23.07", "20.57", "9.93"],
      ["Sce-2", "A2C", "6.04", "20.34", "10.50"],
      ["Sce-2", "DQN", "2.31", "27.72", "9.81"],
      ["Sce-2", "PPO", "15.05", "20.75", "14.37"],
      ["Sce-2", "RPPO", "4.10", "25.70", "17.10"],
      ["Sce-2", "Ours", "31.66", "20.59", "11.33"],
      ["Sce-3", "A2C", "4.87", "20.18", "10.00"],
      ["Sce-3", "DQN", "11.83", "20.71", "12.18"],
      ["Sce-3", "PPO", "58.21", "20.13", "10.00"],
      ["Sce-3", "RPPO", "34.19", "20.15", "9.46"],
      ["Sce-3", "Ours", "61.07", "20.93", "8.95"]
    ]
  },
  table3: {
    title: "Table III. Multi-Metric Comparison vs. State-of-the-Art Baselines",
    caption:
      "Safety and efficiency comparison over Human Interference, Traffic Accident, and Traffic Flow Oscillation.",
    searchable: true,
    sortable: true,
    columns: [
      "Scenario",
      "Model",
      "Avg. Speed",
      "Avg. HWD",
      "Min. TTC",
      "Max. DRAC",
      "Collision Rate",
      "Pass Rate"
    ],
    rows: [
      ["Human Interference", "SuPLC", "22.58", "9.68", "0.00", "6.00", "1.00", "0.00"],
      ["Human Interference", "SiPLC", "22.58", "9.68", "0.00", "6.00", "1.00", "0.00"],
      ["Human Interference", "DRL", "20.46", "10.00", "5.80", "0.25", "0.00", "1.00"],
      ["Human Interference", "Ours", "20.57", "9.93", "7.15", "0.13", "0.00", "1.00"],
      ["Traffic Accident", "SuPLC", "21.96", "10.18", "2.75", "0.51", "0.52", "0.29"],
      ["Traffic Accident", "SiPLC", "20.81", "10.15", "4.69", "0.23", "0.54", "0.21"],
      ["Traffic Accident", "DRL", "21.13", "14.10", "1.50", "0.90", "0.19", "0.91"],
      ["Traffic Accident", "Ours", "20.59", "11.33", "1.58", "0.82", "0.00", "1.00"],
      ["Traffic Flow Oscillation", "SuPLC", "20.28", "10.13", "1.47", "1.05", "0.03", "0.96"],
      ["Traffic Flow Oscillation", "SiPLC", "19.68", "10.15", "1.73", "0.93", "0.03", "0.97"],
      ["Traffic Flow Oscillation", "DRL", "20.93", "10.08", "2.60", "1.40", "0.09", "0.91"],
      ["Traffic Flow Oscillation", "Ours", "20.93", "8.95", "3.19", "0.44", "0.00", "1.00"]
    ]
  },
  table4: {
    title: "Table IV. Cross-Level Transfer Performance",
    caption:
      "Generalization under traffic-distribution shifts (Simple/Medium/Hard).",
    searchable: true,
    sortable: true,
    columns: [
      "Original Level",
      "Applied Level",
      "Evaluation Reward (Ours)",
      "Evaluation Reward (DRL)",
      "Collision Rate (Ours)",
      "Collision Rate (DRL)"
    ],
    rows: [
      ["Hard", "Simple", "54.73", "50.24", "0.00", "0.12"],
      ["Hard", "Medium", "53.49", "47.55", "0.00", "0.17"],
      ["Hard", "Hard", "54.70", "16.87", "0.02", "0.78"],
      ["Medium", "Simple", "54.60", "46.75", "0.00", "0.15"],
      ["Medium", "Medium", "51.64", "50.72", "0.00", "0.09"],
      ["Medium", "Hard", "49.57", "4.17", "0.05", "1.00"],
      ["Simple", "Simple", "53.56", "47.73", "0.03", "0.18"],
      ["Simple", "Medium", "49.83", "47.05", "0.07", "0.27"],
      ["Simple", "Hard", "35.48", "6.47", "0.37", "1.00"]
    ]
  },
  tableExt: {
    title: "Extended Scenario Table",
    caption:
      "Additional scenario evaluation on Main Road, In Ramp, Overtaking, and Game Theory Based Traffic Flow.",
    searchable: true,
    sortable: true,
    columns: [
      "Scenario",
      "Model",
      "Avg. Speed",
      "Avg. HWD",
      "Min. TTC",
      "Max. DRAC",
      "Collision Rate",
      "Pass Rate"
    ],
    rows: [
      ["Main Road", "SuPLC", "20.55", "10.06", "2.51", "1.37", "0.05", "0.92"],
      ["Main Road", "SiPLC", "20.71", "10.07", "2.47", "0.93", "0.10", "0.88"],
      ["Main Road", "DRL", "18.54", "11.17", "3.46", "0.63", "0.06", "0.94"],
      ["Main Road", "Ours", "18.61", "9.86", "3.65", "0.46", "0.00", "1.00"],
      ["In Ramp", "SuPLC", "9.25", "10.86", "2.05", "1.23", "0.06", "0.12"],
      ["In Ramp", "SiPLC", "10.29", "10.85", "2.05", "1.17", "0.03", "0.16"],
      ["In Ramp", "DRL", "21.94", "10.34", "5.08", "0.36", "0.20", "0.76"],
      ["In Ramp", "Ours", "20.74", "10.07", "7.57", "0.19", "0.00", "0.84"],
      ["Overtaking", "SuPLC", "23.12", "10.75", "3.16", "0.96", "0.65", "0.18"],
      ["Overtaking", "SiPLC", "22.78", "10.64", "3.33", "2.06", "0.68", "0.17"],
      ["Overtaking", "DRL", "18.85", "11.47", "1.19", "2.66", "0.12", "0.88"],
      ["Overtaking", "Ours", "19.66", "9.35", "1.87", "1.69", "0.00", "0.99"],
      ["Game Theory Based Traffic Flow", "SuPLC", "23.42", "10.16", "3.37", "0.22", "0.68", "0.29"],
      ["Game Theory Based Traffic Flow", "SiPLC", "20.67", "10.10", "4.23", "0.32", "0.25", "0.71"],
      ["Game Theory Based Traffic Flow", "DRL", "20.20", "11.31", "0.53", "3.91", "0.35", "0.65"],
      ["Game Theory Based Traffic Flow", "Ours", "20.60", "10.01", "0.73", "1.67", "0.02", "0.98"]
    ]
  }
};

const VIDEOS = [
  {
    group: "Software-in-the-loop (SIL)",
    title: "Human Interference",
    file: "assets/videos/sil/human-interference.mp4",
    note: "Adaptive response under unpredictable HDV interaction.",
    status: "available"
  },
  {
    group: "Software-in-the-loop (SIL)",
    title: "Traffic Accidents",
    file: "assets/videos/sil/traffic-accidents.mp4",
    note: "Dynamic obstacle avoidance and safe platoon reconfiguration.",
    status: "available"
  },
  {
    group: "Software-in-the-loop (SIL)",
    title: "Fluctuations in Traffic Flow",
    file: "assets/videos/sil/traffic-flow-fluctuations.mp4",
    note: "Robust control under oscillatory traffic disturbances.",
    status: "available"
  },
  {
    group: "Hardware-in-the-loop (HIL)",
    title: "Human Interference",
    file: "assets/videos/hil/human-interference.mp4",
    note: "HIL verification with real-time control loop integration.",
    status: "available"
  },
  {
    group: "Hardware-in-the-loop (HIL)",
    title: "Traffic Accidents",
    file: "assets/videos/hil/traffic-accidents.mp4",
    note: "Coordinated decision-control adaptation on HIL platform.",
    status: "available"
  },
  {
    group: "Hardware-in-the-loop (HIL)",
    title: "Fluctuations in Traffic Flow",
    file: "assets/videos/hil/traffic-flow-fluctuations.mp4",
    note: "Maintains safety and efficiency under unstable flow conditions.",
    status: "available"
  },
  {
    group: "Additional Scenarios",
    title: "On the Main Road of the Highway",
    file: "assets/videos/additional/highway-main-road.mp4",
    note: "Platoon coordination on the highway main road.",
    status: "available"
  },
  {
    group: "Additional Scenarios",
    title: "On the Highway Ramps",
    file: "assets/videos/additional/highway-ramps.mp4",
    note: "Platoon coordination around highway ramps.",
    status: "available"
  },
  {
    group: "Additional Scenarios",
    title: "Overtaking on a Two-way Single-lane Road",
    file: "assets/videos/additional/two-way-overtaking.mp4",
    note: "Overtaking on a two-way single-lane road.",
    status: "available"
  }
];

const BIBTEX = `@ARTICLE{xu2026tricod,
  author={Xu, Chengkai and Deng, Zihao and Liu, Jiaqi and Kong, Aijing and Tang, Yu and Huang, Chao and Hang, Peng},
  journal={IEEE Transactions on Vehicular Technology}, 
  title={Towards Safe and Robust Autonomous Vehicle Platooning: A Self-Organizing Cooperative Decision-making Framework}, 
  year={2026},
  volume={},
  number={},
  pages={1-14},
  keywords={Aerospace engineering;Oscillators;Central Processing Unit;Circuits and systems;Electronic circuits;Radio access networks;Regional area networks;Electronic mail;Vehicular ad hoc networks;Radio frequency;Autonomous Vehicle Platooning;Deep Reinforcement Learning;Mixed Traffic Flows;Self-Organized Cooperative Decision-making},
  doi={10.1109/TVT.2026.3681206}}
`;

window.SITE_META = SITE_META;
window.ABSTRACT = ABSTRACT;
window.CONTRIBUTIONS = CONTRIBUTIONS;
window.HIGHLIGHTS = HIGHLIGHTS;
window.FIGURES = FIGURES;
window.TABLES = TABLES;
window.VIDEOS = VIDEOS;
window.BIBTEX = BIBTEX;
